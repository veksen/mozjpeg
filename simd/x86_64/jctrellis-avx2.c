/*
 * jctrellis-avx2.c - trellis quantization (64-bit AVX2)
 *
 * For conditions of distribution and use, see the accompanying README.ijg
 * file.
 *
 * This is quantize_trellis() from jcdctmgr.c for the usual settings.  If the
 * compiler evaluates the C code in single precision, in the written order and
 * without fused multiply-add, then both choose exactly the same coefficients
 * (jcdctmgr.c doesn't call this otherwise): every cost that can win is computed
 * with the same single-precision operations in the same order as in the C
 * code, and a candidate is skipped only if its cost is higher by more than the
 * rounding error of the costs being compared.
 *
 * What makes it fast is mostly not the vectors:
 *
 * - Of the 1 to 10 candidate values of a coefficient, only the largest two can
 *   win: the distortion of the others is much too high.  Hence, the best value
 *   for a given zero run can be computed before the search, for all
 *   coefficients at once.
 * - The best predecessor of a nonzero coefficient is nearly always the last
 *   one.  A lower bound of the cost of all others shows this without visiting
 *   them (see search_back().)
 * - The search doesn't depend on the data in any other way, so eight blocks
 *   can be searched at once without mispredicted branches.
 */

#define JPEG_INTERNALS
#include "../../jinclude.h"
#include "../../jpeglib.h"
#include "../../jsimd.h"
#include "../../jdct.h"
#include "../../jsimddct.h"
#include "../jsimd.h"
#include "../../jpeg_nbits.h"

#include <immintrin.h>
#include <math.h>

#define ALIGN32  __attribute__((aligned(32)))

#define LANES  8
#define GROUPS  4               /* groups of LANES blocks in a batch (even) */
#define BATCH  (GROUPS * LANES)
/* Nodes per lane.  When a block is added to the shortest list, then that has at
 * most GROUPS - 1 blocks. */
#define MAX_NODES  (GROUPS * DCTSIZE2)
#define MAX_COST  1e38f
#define MAX_COEF  1023

/* The rounding errors in a comparison of two paths are at most 14 half ulps of
 * the highest cost, which is the distortion of the empty block plus the bits
 * of one coefficient.  This is more than twice that.
 */
#define ERROR_SCALE  (1.0f / 524288.0f)
#define ERROR_BIAS  4096.0f

/* What the search needs to know about a position in zigzag order */
typedef struct {
  float quant;                  /* divisor (8 * quantval) */
  float weight;                 /* weight of the squared error */
  float eob_cost;               /* bits for the EOB after a nonzero here */
  int natural;                  /* position in natural order */
  float min_nonzero;            /* square of the lowest input != 0 */
  int pad[3];
} position;

/* A node of the search is a nonzero coefficient or the start of a block (at
 * position Ss - 1).  Each lane goes through the nodes of several blocks, one
 * after the other.
 */
typedef struct {
  int pos[LANES];               /* position in zigzag order */
  int offset[LANES];            /* index of the coefficient in the batch */
  int is_start[LANES];
  int input[LANES];             /* coefficient to quantize */
  float quant[LANES], weight[LANES], lambda[LANES];
  int rate_index[LANES];        /* 16 * zero run + bits of high value */
  int high[LANES], low[LANES];  /* the two candidates (magnitude) */
  float high_dist[LANES], low_dist[LANES];
  float other_dist[LANES];      /* no other candidate has a lower one */
  float zero_dist[LANES];       /* of the block up to and including pos */
  float prior_dist[LANES];      /* same, excluding pos */
  float run_dist[LANES];        /* of the zeros since the previous node */
  float block_dist[LANES];      /* of the whole block */
  float eob_cost[LANES];
  float error[LANES];           /* bound of the rounding errors */
  float cost[LANES];            /* bits + distortion after previous node */
  float margin[LANES];          /* see search() */
  float total[LANES];           /* cost of best path up to here */
  float min_gain[LANES];        /* lowest total - zero_dist of earlier nodes */
  int prev[LANES];              /* previous node on the best path */
  int value[LANES];             /* and quantized value */
} node;

/* jsimd_init_quantize_trellis_avx2() aligns this to 32 bytes.  The vectors in
 * it are aligned, too, because the size of everything before them is a multiple
 * of 32 bytes.
 */
typedef struct {
  position positions[DCTSIZE2];
  /* bits for a coefficient by zero run and size, and the lowest number of bits
   * for the same size after any longer run */
  float rate[DCTSIZE2][16], longer_rate[DCTSIZE2][16];
  float lambda[BATCH], block_dist[BATCH];
  UINT8 nonzero[BATCH][8];      /* bit mask in zigzag order */
  float square[GROUPS][DCTSIZE2][LANES];  /* squared coefs in natural order */
  float zero_dist[GROUPS][DCTSIZE2][LANES];  /* sums in zigzag order */
  JCOEF keep[DCTSIZE2];         /* -1 if outside of the spectral band */
  unsigned short list[LANES][MAX_NODES + 16];  /* 64 * block + position */
  node nodes[MAX_NODES];

  /* The DC search */
  float dc_cost[LANES];
  boolean dc_narrow;            /* only the first 4 candidates are used */
  float min_dc_lambda;          /* lowest lambda for 8 of 9 candidates */
  float min_narrow_lambda;      /* same, for 4 candidates */
  UINT8 dc_rate[4096 + 64];     /* bits by DC difference + 2048 + 32 */

  /* What the tables above were computed from */
  boolean initialized;
  int Ss, Se;
  UINT16 quantval[DCTSIZE2];
  char ac_sizes[256], dc_sizes[12];

  UINT8 bit_index[256][8];      /* the positions of the ones in a byte */
} workspace;

/* One block of the DC search */
typedef struct {
  JCOEF first;                  /* magnitude of first candidate */
  JCOEF sign;
  UINT8 prev[LANES];            /* best candidate in the previous block */
} dc_node;


#define LOAD_PS(p)  _mm256_load_ps(p)
#define LOAD_SI(p)  _mm256_load_si256((const __m256i *)(p))
#define STORE_PS(p, v)  _mm256_store_ps(p, v)
#define STORE_SI(p, v)  _mm256_store_si256((__m256i *)(p), v)


GLOBAL(void *)
jsimd_init_quantize_trellis_avx2(j_compress_ptr cinfo)
{
  /* The memory manager's alignment can be set to less than 32 (ALIGN_SIZE). */
  void *mem;
  workspace *w;

  /* Leave some room for the header that the memory manager adds. */
  if (cinfo->mem->max_alloc_chunk < (long)sizeof(workspace) + 1024)
    return NULL;

  mem = (*cinfo->mem->alloc_large) ((j_common_ptr)cinfo, JPOOL_IMAGE,
                                    sizeof(workspace) + 31);
  w = (workspace *)(((size_t)mem + 31) & ~(size_t)31);

  w->initialized = FALSE;
  return w;
}


/*
 * Compute the tables that depend on the quantization and Huffman tables.
 * Return FALSE if the vector code can't handle them.
 */

LOCAL(boolean)
init_tables(workspace *w, int Ss, int Se, const UINT16 *quantval,
            const char *dc_sizes, const char *ac_sizes)
{
  int i, k, run;
  __m256 lo_min = _mm256_set1_ps(MAX_COST), hi_min = lo_min;
  float step;

  if (w->initialized && w->Ss == Ss && w->Se == Se &&
      !memcmp(w->quantval, quantval, sizeof(w->quantval)) &&
      !memcmp(w->ac_sizes, ac_sizes, sizeof(w->ac_sizes)) &&
      !memcmp(w->dc_sizes, dc_sizes, sizeof(w->dc_sizes)))
    return TRUE;
  w->initialized = FALSE;

  for (i = 0; i < 256; i++) {
    int n = 0;

    for (k = 0; k < 8; k++)
      if (i & (1 << k))
        w->bit_index[i][n++] = (UINT8)k;
  }

  /* All symbols need a code, and the weights must be positive. */
  if (ac_sizes[0xf0] == 0)
    return FALSE;
  for (i = 0; i < 256; i += 16)
    for (k = 1; k <= 10; k++)
      if (ac_sizes[i + k] == 0)
        return FALSE;
  for (i = 0; i < DCTSIZE2; i++)
    if (quantval[i] > 46340)
      return FALSE;

  for (run = DCTSIZE2 - 1; run >= 0; run--) {
    const __m256i lo_bits = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m128i sizes =
      _mm_loadu_si128((const __m128i *)&ac_sizes[16 * (run & 15)]);
    __m256i bits = _mm256_add_epi32(lo_bits,
      _mm256_set1_epi32((run >> 4) * ac_sizes[0xf0]));
    __m256 lo = _mm256_cvtepi32_ps(
      _mm256_add_epi32(_mm256_cvtepi8_epi32(sizes), bits));
    __m256 hi = _mm256_cvtepi32_ps(
      _mm256_add_epi32(_mm256_cvtepi8_epi32(_mm_srli_si128(sizes, 8)),
                       _mm256_add_epi32(bits, _mm256_set1_epi32(8))));
    lo = _mm256_blend_ps(lo, _mm256_set1_ps(MAX_COST), 1);  /* EOB, ZRL */
    STORE_PS(w->rate[run], lo);
    STORE_PS(w->rate[run] + 8, hi);
    STORE_PS(w->longer_rate[run], lo_min);
    STORE_PS(w->longer_rate[run] + 8, hi_min);
    lo_min = _mm256_min_ps(lo_min, lo);
    hi_min = _mm256_min_ps(hi_min, hi);
  }

  memset(w->positions, 0, sizeof(w->positions));
  for (i = 0; i < DCTSIZE2; i++)
    w->keep[i] = -1;
  /* No input, so the start of a block has no cost */
  w->positions[Ss - 1].quant = 1.0f;
  w->positions[Ss - 1].eob_cost = ac_sizes[0];
  for (i = Ss; i <= Se; i++) {
    position *p = &w->positions[i];
    int z = jpeg_natural_order[i], half = 4 * quantval[z];

    p->quant = (float)(8 * quantval[z]);
    p->weight = (float)(1.0 / (quantval[z] * quantval[z]));
    p->eob_cost = (i < Se) ? ac_sizes[0] : 0;
    p->natural = z;
    p->min_nonzero = (float)half * (float)half;
    w->keep[z] = 0;
  }

  /* search_dc() leaves out candidates that can't win.  Taking the nearest value
   * instead of one up to 4 steps away changes the bits of this and the next
   * difference by at most the largest step below each.  On the other hand, it
   * lowers the squared error by at least 16 steps for the farthest of the nine
   * candidates and by at least 4 steps for all but the nearest four.  (Lambda
   * is relative to 1/8 of a step.)
   */
  memset(w->dc_rate, 0, sizeof(w->dc_rate));
  w->dc_rate[2048 + 32] = (UINT8)dc_sizes[0];
  step = 0;
  for (i = 1; i < 12; i++) {
    int bits = i + dc_sizes[i], size = 1 << (i - 1);

    memset(&w->dc_rate[2048 + 32 + size], bits, size);
    memset(&w->dc_rate[2048 + 32 + 1 - 2 * size], bits, size);
    for (k = (i <= 3) ? 0 : i - 1; k < i; k++)
      step = MAX(step, (float)abs(bits - (k + dc_sizes[k])));
  }
  w->min_dc_lambda = (2.0f * step + 1.0f) / (16 * 64);
  w->min_narrow_lambda = (2.0f * step + 1.0f) / (4 * 64);

  w->Ss = Ss;
  w->Se = Se;
  memcpy(w->quantval, quantval, sizeof(w->quantval));
  memcpy(w->ac_sizes, ac_sizes, sizeof(w->ac_sizes));
  memcpy(w->dc_sizes, dc_sizes, sizeof(w->dc_sizes));
  w->initialized = TRUE;
  return TRUE;
}


/*
 * Transpose and square the coefficients of a group of blocks and compute
 * lambda for each block.
 */

LOCAL(void)
square_coefs(workspace *w, int group, JBLOCKROW src, int num_blocks,
             double lambda_num, double lambda_den)
{
  const __m256d num = _mm256_set1_pd(lambda_num);
  const __m256d den = _mm256_set1_pd(lambda_den);
  const __m256d count = _mm256_set1_pd(63.0);
  float (*square)[LANES] = w->square[group];
  const JCOEF *block[LANES];
  __m256 sum[4], norm;
  __m256d lo, hi;
  int i, k;

  for (k = 0; k < LANES; k++)
    block[k] = src[MIN(k, num_blocks - 1)];

  for (i = 0; i < DCTSIZE2; i += 16) {
    __m256i a[8], b[8];

    for (k = 0; k < 4; k++) {
      __m256i s = _mm256_loadu_si256((const __m256i *)(block[k] + i));
      __m256i t = _mm256_loadu_si256((const __m256i *)(block[k + 4] + i));
      a[2 * k] = _mm256_unpacklo_epi16(s, t);
      a[2 * k + 1] = _mm256_unpackhi_epi16(s, t);
    }
    for (k = 0; k < 4; k++) {
      b[2 * k] = _mm256_unpacklo_epi16(a[k], a[k + 4]);
      b[2 * k + 1] = _mm256_unpackhi_epi16(a[k], a[k + 4]);
    }
    for (k = 0; k < 4; k++) {
      a[2 * k] = _mm256_unpacklo_epi16(b[k], b[k + 4]);
      a[2 * k + 1] = _mm256_unpackhi_epi16(b[k], b[k + 4]);
    }
    for (k = 0; k < 8; k++) {
      __m256i x = _mm256_abs_epi16(a[k]);
      __m256i s = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(x));
      __m256i t = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(x, 1));
      STORE_PS(square[i + k], _mm256_cvtepi32_ps(_mm256_madd_epi16(s, s)));
      STORE_PS(square[i + k + 8], _mm256_cvtepi32_ps(_mm256_madd_epi16(t, t)));
    }
  }

  /* The order of the additions matters only if the sum has more bits than the
   * mantissa. */
  sum[0] = _mm256_setzero_ps();
  for (k = 1; k < 4; k++)
    sum[k] = LOAD_PS(square[k]);
  for (i = 4; i < DCTSIZE2; i += 4)
    for (k = 0; k < 4; k++)
      sum[k] = _mm256_add_ps(sum[k], LOAD_PS(square[i + k]));
  norm = _mm256_add_ps(_mm256_add_ps(sum[0], sum[1]),
                       _mm256_add_ps(sum[2], sum[3]));
  if (_mm256_movemask_ps(_mm256_cmp_ps(norm, _mm256_set1_ps(16777216.0f),
                                       _CMP_GE_OQ))) {
    norm = _mm256_setzero_ps();
    for (i = 1; i < DCTSIZE2; i++)
      norm = _mm256_add_ps(norm, LOAD_PS(square[i]));
  }

  lo = _mm256_div_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(norm)), count);
  hi = _mm256_div_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(norm, 1)), count);
  lo = _mm256_cvtps_pd(_mm256_cvtpd_ps(lo));
  hi = _mm256_cvtps_pd(_mm256_cvtpd_ps(hi));
  if (lambda_den > 0.0) {
    lo = _mm256_div_pd(num, _mm256_add_pd(den, lo));
    hi = _mm256_div_pd(num, _mm256_add_pd(den, hi));
  } else
    lo = hi = num;
  STORE_PS(w->lambda + LANES * group,
           _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(lo)),
                                _mm256_cvtpd_ps(hi), 1));
}


/*
 * Accumulate the distortion of zeroed coefficients in zigzag order and find
 * the coefficients that don't quantize to zero.  This takes two groups at once
 * because each addition has to wait for the previous one.
 */

LOCAL(void)
accumulate_zero_dist(workspace *w, int group)
{
  const __m256 lambda0 = LOAD_PS(w->lambda + LANES * group);
  const __m256 lambda1 = LOAD_PS(w->lambda + LANES * (group + 1));
  float (*dist)[DCTSIZE2][LANES] = &w->zero_dist[group];
  __m256 sum0 = _mm256_setzero_ps(), sum1 = sum0;
  ALIGN32 UINT8 mask[2][DCTSIZE2];
  int i, k;

  memset(mask, 0, sizeof(mask));
  STORE_PS(dist[0][w->Ss - 1], sum0);
  STORE_PS(dist[1][w->Ss - 1], sum1);
  for (i = w->Ss; i <= w->Se; i++) {
    const position *p = &w->positions[i];
    __m256 x0 = LOAD_PS(w->square[group][p->natural]);
    __m256 x1 = LOAD_PS(w->square[group + 1][p->natural]);
    __m256 min_nonzero = _mm256_broadcast_ss(&p->min_nonzero);
    __m256 weight = _mm256_broadcast_ss(&p->weight);

    mask[0][i] = (UINT8)_mm256_movemask_ps(_mm256_cmp_ps(x0, min_nonzero,
                                                         _CMP_GE_OQ));
    mask[1][i] = (UINT8)_mm256_movemask_ps(_mm256_cmp_ps(x1, min_nonzero,
                                                         _CMP_GE_OQ));
    x0 = _mm256_mul_ps(_mm256_mul_ps(x0, lambda0), weight);
    x1 = _mm256_mul_ps(_mm256_mul_ps(x1, lambda1), weight);
    sum0 = _mm256_add_ps(x0, sum0);
    sum1 = _mm256_add_ps(x1, sum1);
    STORE_PS(dist[0][i], sum0);
    STORE_PS(dist[1][i], sum1);
  }
  STORE_PS(w->block_dist + LANES * group, sum0);
  STORE_PS(w->block_dist + LANES * (group + 1), sum1);

  /* From a byte per position to a byte per eight positions of a block */
  for (k = 0; k < 2; k++) {
    __m256i lo = LOAD_SI(mask[k]), hi = LOAD_SI(mask[k] + 32);

    for (i = LANES - 1; i >= 0; i--) {
      __m128i nonzero =
        _mm_unpacklo_epi32(_mm_cvtsi32_si128(_mm256_movemask_epi8(lo)),
                           _mm_cvtsi32_si128(_mm256_movemask_epi8(hi)));

      _mm_storel_epi64((__m128i *)w->nonzero[LANES * (group + k) + i],
                       nonzero);
      lo = _mm256_add_epi8(lo, lo);
      hi = _mm256_add_epi8(hi, hi);
    }
  }
}


/*
 * Distribute the blocks that have nonzero coefficients over the lanes, list
 * the nodes of each lane, and return the length of the longest list.  The
 * other lists are filled up with block starts, which don't do anything.
 */

LOCAL(int)
list_nodes(workspace *w, int num_blocks)
{
  const __m128i ones = _mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3,
                                     1, 2, 2, 3, 2, 3, 3, 4);
  const __m128i low_nibble = _mm_set1_epi8(15);
  const int start = w->Ss - 1;
  const __m128i start_bit =
    _mm_sll_epi64(_mm_cvtsi32_si128(1), _mm_cvtsi32_si128(start));
  /* An unaligned load from here gives all ones in one element. */
  static const short one_lane[2 * LANES] = { 0, 0, 0, 0, 0, 0, 0, -1 };
  __m128i num_nodes = _mm_setzero_si128();
  unsigned short counts[LANES];
  int max_nodes = 0, lane, bi, k;

  for (bi = 0; bi < num_blocks; bi++) {
    __m128i bits, count, base = _mm_set1_epi16((short)(DCTSIZE2 * bi));
    UINT8 nonzero[16], begin[16];
    unsigned short *list;
    int shortest;

    /* Append the block to the shortest list. */
    shortest = _mm_cvtsi128_si32(_mm_minpos_epu16(num_nodes));
    lane = shortest >> 16;
    shortest &= 0xffff;
    list = &w->list[lane][shortest];

    bits = _mm_loadl_epi64((const __m128i *)w->nonzero[bi]);
    bits = _mm_or_si128(bits, start_bit);
    _mm_storeu_si128((__m128i *)nonzero, bits);
    /* Count the ones in all bytes before each byte. */
    count = _mm_add_epi8(
      _mm_shuffle_epi8(ones, _mm_and_si128(bits, low_nibble)),
      _mm_shuffle_epi8(ones, _mm_and_si128(_mm_srli_epi16(bits, 4),
                                           low_nibble)));
    count = _mm_add_epi8(count, _mm_slli_epi64(count, 8));
    count = _mm_add_epi8(count, _mm_slli_epi64(count, 16));
    count = _mm_add_epi8(count, _mm_slli_epi64(count, 32));
    _mm_storeu_si128((__m128i *)begin, _mm_slli_si128(count, 1));

    for (k = 0; k < 8; k++) {
      __m128i index =
        _mm_loadl_epi64((const __m128i *)w->bit_index[nonzero[k]]);

      _mm_storeu_si128((__m128i *)&list[begin[k]],
                       _mm_add_epi16(_mm_cvtepu8_epi16(index), base));
      base = _mm_add_epi16(base, _mm_set1_epi16(8));
    }
    /* If there is only the start, then the next block overwrites it. */
    k = (begin[8] > 1) ? begin[8] : 0;
    num_nodes = _mm_add_epi16(num_nodes,
      _mm_and_si128(_mm_set1_epi16((short)k),
        _mm_loadu_si128((const __m128i *)&one_lane[LANES - 1 - lane])));
    max_nodes = MAX(max_nodes, shortest + k);
  }

  _mm_storeu_si128((__m128i *)counts, num_nodes);
  for (lane = 0; lane < LANES; lane++)
    for (k = counts[lane]; k < max_nodes; k += 8)
      _mm_storeu_si128((__m128i *)&w->list[lane][k],
                       _mm_set1_epi16((short)start));

  return max_nodes;
}


/* The gather instructions keep the elements of the destination that are masked
 * out, so they have to wait for it even if none are.  GCC knows that none are,
 * and it doesn't clear the register then.  Thus, hide the mask from it.
 */
#define GATHER_PS(p, index) \
  _mm256_mask_i32gather_ps(_mm256_setzero_ps(), p, index, \
                           _mm256_castsi256_ps(all), 4)
#define GATHER_EPI32(p, index, scale) \
  _mm256_mask_i32gather_epi32(_mm256_setzero_si256(), (const int *)(p), \
                              index, all, scale)

/*
 * Collect the inputs of the search.
 */

LOCAL(void)
load_nodes(workspace *w, int num_nodes, JBLOCKROW src)
{
  static const volatile int ones = -1;
  const __m256i all = _mm256_set1_epi32(ones);
  const __m256i one = _mm256_set1_epi32(1);
  const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  const __m256i lists =
    _mm256_mullo_epi32(lanes, _mm256_set1_epi32(MAX_NODES + 16));
  const __m256i start = _mm256_set1_epi32(w->Ss - 1);
  const float *zero_dist = w->zero_dist[0][0];
  __m256 prev_dist = _mm256_setzero_ps();
  __m256i prev_pos = start;
  int k;

  for (k = 0; k < num_nodes; k++) {
    node *n = &w->nodes[k];
    __m256i item = _mm256_and_si256(GATHER_EPI32(&w->list[0][k], lists, 2),
                                    _mm256_set1_epi32(0xffff));
    __m256i pos = _mm256_and_si256(item, _mm256_set1_epi32(DCTSIZE2 - 1));
    __m256i block = _mm256_srli_epi32(item, 6);
    __m256i is_start = _mm256_cmpeq_epi32(pos, start), index, run;
    __m256 dist, prior_dist;

    STORE_SI(n->pos, pos);
    STORE_SI(n->is_start, is_start);
    STORE_PS(n->lambda, GATHER_PS(w->lambda, block));
    STORE_PS(n->block_dist, GATHER_PS(w->block_dist, block));

    /* 512 * group + 8 * pos + column */
    index = _mm256_andnot_si256(_mm256_set1_epi32(LANES - 1), block);
    index = _mm256_add_epi32(_mm256_slli_epi32(index, 6),
                             _mm256_slli_epi32(pos, 3));
    index = _mm256_add_epi32(index,
      _mm256_and_si256(block, _mm256_set1_epi32(LANES - 1)));
    dist = GATHER_PS(zero_dist, index);
    index = _mm256_sub_epi32(index,
                             _mm256_andnot_si256(is_start,
                                                 _mm256_set1_epi32(8)));
    prior_dist = GATHER_PS(zero_dist, index);
    STORE_PS(n->zero_dist, dist);
    STORE_PS(n->prior_dist, prior_dist);
    STORE_PS(n->run_dist, _mm256_sub_ps(prior_dist, prev_dist));
    prev_dist = dist;

    run = _mm256_sub_epi32(_mm256_sub_epi32(pos, prev_pos), one);
    run = _mm256_max_epi32(run, _mm256_setzero_si256());
    STORE_SI(n->rate_index, _mm256_slli_epi32(run, 4));
    prev_pos = pos;
    STORE_SI(n->offset, _mm256_slli_epi32(block, 6));
  }

  /* A separate loop is faster because there are fewer dependent loads. */
  for (k = 0; k < num_nodes; k++) {
    node *n = &w->nodes[k];
    __m256 a, b, c, d, s, t;
    __m256i offset, index;

#define LOAD_2_POSITIONS(i) \
  _mm256_insertf128_ps(_mm256_castps128_ps256( \
                         _mm_load_ps(&w->positions[n->pos[i]].quant)), \
                       _mm_load_ps(&w->positions[n->pos[i + 4]].quant), 1)
    a = LOAD_2_POSITIONS(0);
    b = LOAD_2_POSITIONS(1);
    c = LOAD_2_POSITIONS(2);
    d = LOAD_2_POSITIONS(3);
    s = _mm256_unpacklo_ps(a, b);
    t = _mm256_unpacklo_ps(c, d);
    STORE_PS(n->quant, _mm256_shuffle_ps(s, t, 0x44));
    STORE_PS(n->weight, _mm256_shuffle_ps(s, t, 0xee));
    s = _mm256_unpackhi_ps(a, b);
    t = _mm256_unpackhi_ps(c, d);
    STORE_PS(n->eob_cost, _mm256_shuffle_ps(s, t, 0x44));
    offset = _mm256_castps_si256(_mm256_shuffle_ps(s, t, 0xee));
    offset = _mm256_add_epi32(offset, LOAD_SI(n->offset));
    STORE_SI(n->offset, offset);

    /* The upper half of 32 bits ending with the coefficient.  (The input of
     * the start of a block doesn't matter.) */
    index = _mm256_sub_epi32(_mm256_max_epi32(offset, one), one);
    STORE_SI(n->input,
             _mm256_srai_epi32(GATHER_EPI32(src[0], index, 2), 16));
  }
}


/*
 * Compute the two candidates of each node and their distortion.
 */

LOCAL(void)
compute_candidates(workspace *w, int num_nodes)
{
  const __m256i one = _mm256_set1_epi32(1);
  /* If the high value has N bits, then the input is at least 2^(N-1) - 1/2
   * steps, and the values with less than N-1 bits are at most 2^(N-2) - 1
   * steps.  From this follows how much higher their distortion is (divided by
   * lambda.)
   */
  const __m256 other_dist = _mm256_setr_ps(1e30f, 1e30f, 1e30f, 64 * 6,
                                           64 * 20, 64 * 72, 64 * 272,
                                           64 * 1056);
  int k;

  for (k = 0; k < num_nodes; k++) {
    node *n = &w->nodes[k];
    __m256 x = _mm256_cvtepi32_ps(_mm256_abs_epi32(LOAD_SI(n->input)));
    __m256 quant = LOAD_PS(n->quant), weight = LOAD_PS(n->weight);
    __m256 lambda = LOAD_PS(n->lambda), value, dist;
    __m256i high, low, bits;

    /* All these integers and their products are exact in single precision, and
     * the quotient can't be rounded up to the next integer. */
    value = _mm256_add_ps(x, _mm256_mul_ps(quant, _mm256_set1_ps(0.5f)));
    high = _mm256_cvttps_epi32(_mm256_div_ps(value, quant));
    high = _mm256_min_epi32(high, _mm256_set1_epi32(MAX_COEF));
    value = _mm256_cvtepi32_ps(high);
    /* The exponent is the number of bits - 1. */
    bits = _mm256_srli_epi32(_mm256_castps_si256(value), 23);
    bits = _mm256_max_epi32(_mm256_sub_epi32(bits, _mm256_set1_epi32(126)),
                            one);
    low = _mm256_srli_epi32(_mm256_sllv_epi32(one, bits), 1);
    low = _mm256_sub_epi32(low, one);
    STORE_SI(n->high, high);
    STORE_SI(n->low, low);
    STORE_SI(n->rate_index, _mm256_add_epi32(LOAD_SI(n->rate_index), bits));

    dist = _mm256_sub_ps(_mm256_mul_ps(value, quant), x);
    dist = _mm256_mul_ps(_mm256_mul_ps(dist, dist), lambda);
    dist = _mm256_mul_ps(dist, weight);
    STORE_PS(n->high_dist, dist);
    bits = _mm256_min_epi32(bits, _mm256_set1_epi32(7));
    value = _mm256_permutevar8x32_ps(other_dist, bits);
    STORE_PS(n->other_dist,
             _mm256_add_ps(_mm256_mul_ps(value, lambda), dist));

    value = _mm256_cvtepi32_ps(low);
    dist = _mm256_sub_ps(_mm256_mul_ps(value, quant), x);
    dist = _mm256_mul_ps(_mm256_mul_ps(dist, dist), lambda);
    STORE_PS(n->low_dist, _mm256_mul_ps(dist, weight));
  }
}


/*
 * Choose the best value of each node, given that the previous node is its
 * predecessor.
 */

LOCAL(void)
choose_values(workspace *w, int num_nodes)
{
  const float *rate = (const float *)w->rate;
  const float *longer_rate = (const float *)w->longer_rate;
  int k;

  for (k = 0; k < num_nodes; k++) {
    node *n = &w->nodes[k];
    __m256 a, b, c, d, s, t, high_rate, low_rate, high_cost, low_cost;
    __m256 use_low, unsure, cost, longer_cost, margin;
    __m256 high_dist = LOAD_PS(n->high_dist), low_dist = LOAD_PS(n->low_dist);
    __m256 other_dist = LOAD_PS(n->other_dist);
    __m256 is_start = LOAD_PS((float *)n->is_start), error;
    __m256i value, sign = _mm256_srai_epi32(LOAD_SI(n->input), 31);

#define LOAD_RATES(i) \
  _mm_loadh_pi(_mm_castsi128_ps( \
    _mm_loadl_epi64((const __m128i *)&rate[n->rate_index[i] - 1])), \
    (const __m64 *)&longer_rate[n->rate_index[i] - 1])
#define LOAD_2_RATES(i) \
  _mm256_insertf128_ps(_mm256_castps128_ps256(LOAD_RATES(i)), \
                       LOAD_RATES(i + 4), 1)
    a = LOAD_2_RATES(0);
    b = LOAD_2_RATES(1);
    c = LOAD_2_RATES(2);
    d = LOAD_2_RATES(3);
    s = _mm256_shuffle_ps(a, b, 0x44);
    t = _mm256_shuffle_ps(c, d, 0x44);
    low_rate = _mm256_shuffle_ps(s, t, 0x88);
    high_rate = _mm256_shuffle_ps(s, t, 0xdd);

    /* On a tie, the lower value wins.  The same rounding error is going to be
     * added to both costs, so if the higher value wins by next to nothing,
     * then there might be a tie in the end. */
    low_cost = _mm256_add_ps(low_rate, low_dist);
    high_cost = _mm256_add_ps(high_rate, high_dist);
    use_low = _mm256_cmp_ps(low_cost, high_cost, _CMP_LE_OQ);
    cost = _mm256_min_ps(low_cost, high_cost);
    STORE_PS(n->cost, cost);
    error = _mm256_mul_ps(_mm256_add_ps(LOAD_PS(n->block_dist),
                                        _mm256_set1_ps(ERROR_BIAS)),
                          _mm256_set1_ps(ERROR_SCALE));
    STORE_PS(n->error, error);
    unsure = _mm256_cmp_ps(_mm256_sub_ps(low_cost, high_cost), error,
                           _CMP_LE_OQ);
    unsure = _mm256_andnot_ps(use_low, unsure);
    unsure = _mm256_or_ps(unsure,
                          _mm256_cmp_ps(_mm256_sub_ps(other_dist, cost), error,
                                        _CMP_LE_OQ));

    value = _mm256_blendv_epi8(LOAD_SI(n->high), LOAD_SI(n->low),
                               _mm256_castps_si256(use_low));
    STORE_SI(n->value, _mm256_sub_epi32(_mm256_xor_si256(value, sign), sign));

    /* Lower bound of the cost after any longer run */
    s = _mm256_shuffle_ps(a, b, 0xee);
    t = _mm256_shuffle_ps(c, d, 0xee);
    low_rate = _mm256_shuffle_ps(s, t, 0x88);
    high_rate = _mm256_shuffle_ps(s, t, 0xdd);
    longer_cost = _mm256_min_ps(_mm256_add_ps(low_rate, low_dist),
                                _mm256_add_ps(high_rate, high_dist));
    longer_cost = _mm256_min_ps(longer_cost, other_dist);
    margin = _mm256_add_ps(_mm256_sub_ps(cost, longer_cost), error);
    margin = _mm256_blendv_ps(margin, _mm256_set1_ps(2 * MAX_COST), unsure);
    margin = _mm256_blendv_ps(margin, _mm256_set1_ps(-2 * MAX_COST), is_start);
    STORE_PS(n->margin, margin);
  }
}


/*
 * Search the best predecessor and value of a node like the C code does, that
 * is, with all candidates.
 */

LOCAL(float)
search_all(workspace *w, int k, int lane)
{
  node *n = &w->nodes[k], *prev = n;
  int input = n->input[lane], sign = input >> 31, x = abs(input);
  int num_bits = n->rate_index[lane] & 15, bits;
  float dist[16], best = MAX_COST;

  for (bits = 1; bits <= num_bits; bits++) {
    int value = (bits < num_bits) ? (1 << bits) - 1 : n->high[lane];
    int delta = value * (int)n->quant[lane] - x;

    dist[bits] = delta * delta * n->lambda[lane] * n->weight[lane];
  }

  do {
    int run, best_bits = 0;
    float base, min_cost = MAX_COST, longer_cost = MAX_COST;

    prev--;
    run = n->pos[lane] - 1 - prev->pos[lane];
    base = n->prior_dist[lane] - prev->zero_dist[lane] + prev->total[lane];
    for (bits = 1; bits <= num_bits; bits++) {
      float cost = w->rate[run][bits] + dist[bits];

      cost += base;
      if (cost < min_cost) {
        min_cost = cost;
        best_bits = bits;
      }
      cost = w->longer_rate[run][bits] + dist[bits];
      longer_cost = MIN(longer_cost, cost);
    }
    /* We are going backward, so on a tie, the current one wins. */
    if (min_cost <= best) {
      int value = (best_bits < num_bits) ? (1 << best_bits) - 1 :
                                           n->high[lane];

      best = min_cost;
      n->value[lane] = (value ^ sign) - sign;
      n->prev[lane] = (int)(prev - w->nodes);
    }
    longer_cost += n->prior_dist[lane] + prev->min_gain[lane];
    if (longer_cost - best > n->error[lane])
      break;
  } while (!prev->is_start[lane]);

  return best;
}


/*
 * Look for better predecessors than the previous node.  Going from predecessor
 * j to node i costs
 *
 *   bits(run between j and i, value) + distortion(value) +
 *   prior_dist(i) - zero_dist(j) + total(j).
 *
 * total(j) - zero_dist(j) is what the path up to j has gained compared to
 * zeroing everything.  We know the lowest gain of all nodes before j and the
 * lowest number of bits for longer runs, thus we can stop when these together
 * are more than the best cost so far.
 */

LOCAL(float)
search_back(workspace *w, int k, int lane, float best)
{
  node *n = &w->nodes[k], *prev = n - 1;
  int sign = n->input[lane] >> 31;
  int bits = n->rate_index[lane] & 15, best_value = n->value[lane];
  float high_dist = n->high_dist[lane], low_dist = n->low_dist[lane];
  float other_dist = n->other_dist[lane], prior_dist = n->prior_dist[lane];
  float error = n->error[lane];

  if (n->margin[lane] > MAX_COST)       /* unsure */
    return search_all(w, k, lane);

  do {
    int run, value = n->high[lane];
    float base, cost, low_cost, longer_cost;

    prev--;
    run = n->pos[lane] - 1 - prev->pos[lane];
    base = prior_dist - prev->zero_dist[lane] + prev->total[lane];
    if (other_dist + base < best + error)
      return search_all(w, k, lane);
    cost = w->rate[run][bits] + high_dist + base;
    low_cost = w->rate[run][bits - 1] + low_dist + base;
    if (low_cost <= cost) {
      cost = low_cost;
      value = n->low[lane];
    }
    if (cost <= best) {
      best = cost;
      best_value = (value ^ sign) - sign;
      n->prev[lane] = (int)(prev - w->nodes);
    }
    cost = w->longer_rate[run][bits] + high_dist;
    low_cost = w->longer_rate[run][bits - 1] + low_dist;
    longer_cost = MIN(cost, low_cost);
    longer_cost = MIN(longer_cost, other_dist);
    if (longer_cost + prior_dist + prev->min_gain[lane] - best > error)
      break;
  } while (!prev->is_start[lane]);

  n->value[lane] = best_value;
  return best;
}


/*
 * Search the best path through each block, and store the coefficients.
 */

LOCAL(void)
search(workspace *w, int num_nodes, JBLOCKROW coef_blocks, int num_blocks)
{
  __m256 total = _mm256_setzero_ps(), gain = total, min_gain = total;
  __m256 best_cost = total;
  const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  __m256i last = _mm256_setzero_si256();  /* best last node so far */
  JCOEF dc[BATCH];
  int k, bi;

  for (k = 0; k < num_nodes; k++) {
    node *n = &w->nodes[k];
    __m256 is_start = LOAD_PS((float *)n->is_start), cost, better;
    __m256 zero_dist = LOAD_PS(n->zero_dist);
    __m256i number = _mm256_set1_epi32(k);
    unsigned int mask;

    /* The predecessor of a start is the last node of the block before.  Hence,
     * there is a single path through all blocks of a lane. */
    STORE_SI(n->prev,
             _mm256_blendv_epi8(_mm256_set1_epi32(k - 1), last,
                                _mm256_castps_si256(is_start)));

    total = _mm256_add_ps(LOAD_PS(n->run_dist), total);
    total = _mm256_add_ps(LOAD_PS(n->cost), total);
    /* margin is by how much the gain of the previous node may be higher than
     * that of an earlier one without the latter being a better predecessor. */
    mask = _mm256_movemask_ps(_mm256_cmp_ps(LOAD_PS(n->margin),
                                            _mm256_sub_ps(min_gain, gain),
                                            _CMP_GT_OQ));
    if (mask) {
      STORE_PS(n->total, total);
      do {
        int lane = JPEG_NBITS_NONZERO(mask) - 1;
        float best = search_back(w, k, lane, n->total[lane]);
        __m256i is_lane = _mm256_cmpeq_epi32(lanes, _mm256_set1_epi32(lane));

        total = _mm256_blendv_ps(total, _mm256_set1_ps(best),
                                 _mm256_castsi256_ps(is_lane));
        mask ^= 1U << lane;
      } while (mask);
    }

    total = _mm256_andnot_ps(is_start, total);
    STORE_PS(n->total, total);
    min_gain = _mm256_blendv_ps(_mm256_min_ps(min_gain, gain),
                                _mm256_set1_ps(MAX_COST), is_start);
    STORE_PS(n->min_gain, min_gain);
    gain = _mm256_sub_ps(total, zero_dist);

    cost = _mm256_add_ps(total, LOAD_PS(n->block_dist));
    cost = _mm256_add_ps(_mm256_sub_ps(cost, zero_dist), LOAD_PS(n->eob_cost));
    better = _mm256_or_ps(is_start,
                          _mm256_cmp_ps(cost, best_cost, _CMP_LT_OQ));
    last = _mm256_blendv_epi8(last, number, _mm256_castps_si256(better));
    best_cost = _mm256_blendv_ps(best_cost, cost, better);
  }

  /* Clear the coefficients, and store those on the best path.  Block starts
   * have the offset of the DC coefficient, so save that. */
  for (bi = 0; bi < num_blocks; bi++) {
    dc[bi] = coef_blocks[bi][0];
    for (k = 0; k < DCTSIZE2; k += 16) {
      __m256i *coefs = (__m256i *)&coef_blocks[bi][k];

      _mm256_storeu_si256(coefs, _mm256_and_si256(_mm256_loadu_si256(coefs),
                                                  LOAD_SI(&w->keep[k])));
    }
  }
  for (k = num_nodes - 1; k >= 0; k--) {
    node *n = &w->nodes[k];
    __m256i on_path = _mm256_cmpeq_epi32(last, _mm256_set1_epi32(k));
    JCOEF *coefs = coef_blocks[0];
    ALIGN32 int value[LANES];
    int lane;

    STORE_SI(value, _mm256_and_si256(LOAD_SI(n->value), on_path));
    for (lane = 0; lane < LANES; lane++)
      coefs[n->offset[lane]] = (JCOEF)value[lane];
    last = _mm256_blendv_epi8(last, LOAD_SI(n->prev), on_path);
  }
  for (bi = 0; bi < num_blocks; bi++)
    coef_blocks[bi][0] = dc[bi];
}


/*
 * Continue the search for the best DC coefficients.  Return FALSE if there is
 * a block that the vector code can't handle.
 */

LOCAL(boolean)
search_dc(workspace *w, dc_node *n, JBLOCKROW src, int num_blocks,
          boolean is_first, int last_dc_val, int num_candidates)
{
  const __m256 lanes = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7);
  const __m256 max_cost = _mm256_set1_ps(MAX_COST);
  const int quant = 8 * w->quantval[0];
  const float weight = (float)(1.0 / (w->quantval[0] * w->quantval[0]));
  const UINT8 *rate = &w->dc_rate[2048 + 32];
  __m256 cost = LOAD_PS(w->dc_cost);
  boolean prev_narrow = w->dc_narrow;
  int bi, i;

  for (bi = 0; bi < num_blocks; bi++, n++) {
    float lambda = w->lambda[bi];
    int x = abs(src[bi][0]), value = (x + quant / 2) / quant;
    int count = num_candidates;
    boolean narrow = FALSE;
    __m256 dist;

    if (count > LANES) {
      if (!(lambda > w->min_dc_lambda && lambda < 1000.0f))
        return FALSE;
      count = LANES;
    }
    if (count > 4 && lambda > w->min_narrow_lambda && lambda < 1000.0f) {
      narrow = TRUE;
      count = 4;
    }
    /* If the number is even, then there is one more on the nearer side. */
    n->first = (JCOEF)(value - count / 2);
    if (!(count & 1) && x > value * quant)
      n->first++;
    if (n->first + LANES > MAX_COEF)
      return FALSE;
    n->sign = (src[bi][0] < 0) ? -1 : 1;

    dist = _mm256_add_ps(_mm256_set1_ps((float)n->first), lanes);
    dist = _mm256_sub_ps(_mm256_mul_ps(dist, _mm256_set1_ps((float)quant)),
                         _mm256_set1_ps((float)x));
    dist = _mm256_mul_ps(_mm256_mul_ps(dist, dist),
                         _mm256_set1_ps(lambda * weight));

    if (is_first) {
      ALIGN32 float bits[LANES];

      for (i = 0; i < LANES; i++)
        bits[i] = rate[(n->first + i) * n->sign - last_dc_val];
      cost = _mm256_add_ps(LOAD_PS(bits), dist);
      is_first = FALSE;
    } else {
      /* The sign of the difference doesn't matter, so make the current value
       * positive. */
      int step = n->sign * n[-1].sign;
      const UINT8 *r = &rate[n->first - step * n[-1].first];
      __m128i order = _mm_set1_epi32(0x0c080400), prev;

      if (narrow && prev_narrow) {
        __m128 d = _mm256_castps256_ps128(dist), c0, c1, c2, c3, less;
        __m128 prev_cost = _mm256_castps256_ps128(cost);
        __m128i p0, p2;

#define DC_COST_4(i) \
  _mm_add_ps(_mm_add_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32( \
    _mm_loadl_epi64((const __m128i *)(r - step * (i))))), d), \
    _mm_shuffle_ps(prev_cost, prev_cost, (i) * 0x55))

        c0 = DC_COST_4(0);
        c1 = DC_COST_4(1);
        c2 = DC_COST_4(2);
        c3 = DC_COST_4(3);
        less = _mm_cmplt_ps(c1, c0);
        p0 = _mm_and_si128(_mm_castps_si128(less), _mm_set1_epi32(1));
        c0 = _mm_min_ps(c1, c0);
        less = _mm_cmplt_ps(c3, c2);
        p2 = _mm_sub_epi32(_mm_set1_epi32(2), _mm_castps_si128(less));
        c2 = _mm_min_ps(c3, c2);
        less = _mm_cmplt_ps(c2, c0);
        prev = _mm_blendv_epi8(p0, p2, _mm_castps_si128(less));
        cost = _mm256_castps128_ps256(_mm_min_ps(c2, c0));
        prev = _mm_shuffle_epi8(prev, order);
      } else {
        __m256 c[LANES], less;
        __m256 lo = _mm256_permute2f128_ps(cost, cost, 0x00);
        __m256 hi = _mm256_permute2f128_ps(cost, cost, 0x11);
        __m256i best = _mm256_setzero_si256();

#define DC_COST_8(i, half) \
  _mm256_add_ps(_mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32( \
    _mm_loadl_epi64((const __m128i *)(r - step * (i))))), dist), \
    _mm256_shuffle_ps(half, half, ((i) & 3) * 0x55))

        c[0] = DC_COST_8(0, lo);
        c[1] = DC_COST_8(1, lo);
        c[2] = DC_COST_8(2, lo);
        c[3] = DC_COST_8(3, lo);
        c[4] = DC_COST_8(4, hi);
        c[5] = DC_COST_8(5, hi);
        c[6] = DC_COST_8(6, hi);
        c[7] = DC_COST_8(7, hi);
        for (i = 1; i < LANES; i++) {
          less = _mm256_cmp_ps(c[i], c[0], _CMP_LT_OQ);
          c[0] = _mm256_min_ps(c[i], c[0]);
          best = _mm256_blendv_epi8(best, _mm256_set1_epi32(i),
                                    _mm256_castps_si256(less));
        }
        cost = c[0];
        prev = _mm_unpacklo_epi32(
          _mm_shuffle_epi8(_mm256_castsi256_si128(best), order),
          _mm_shuffle_epi8(_mm256_extracti128_si256(best, 1), order));
      }
      _mm_storel_epi64((__m128i *)n->prev, prev);
    }
    cost = _mm256_blendv_ps(max_cost, cost,
                            _mm256_cmp_ps(lanes, _mm256_set1_ps((float)count),
                                          _CMP_LT_OQ));
    prev_narrow = narrow;
  }

  STORE_PS(w->dc_cost, cost);
  w->dc_narrow = prev_narrow;
  return TRUE;
}


/*
 * Returns 0 if nothing was done, 1 if only the AC coefficients were quantized,
 * and 2 if the DC coefficients were, too.
 */

GLOBAL(int)
jsimd_quantize_trellis_avx2(void *work, JBLOCKROW coef_blocks, JBLOCKROW src,
                            JDIMENSION num_blocks, int Ss, int Se,
                            const UINT16 *quantval, const char *dc_sizes,
                            const char *ac_sizes, double lambda_num,
                            double lambda_den, int num_dc_candidates,
                            JCOEF *last_dc_val)
{
  workspace *w = (workspace *)work;
  dc_node *dc_nodes = NULL;
  double max_lambda = (lambda_den > 0.0) ? lambda_num / lambda_den : lambda_num;
  int bi, group;

  /* All costs must be far below MAX_COST. */
  if (!(max_lambda < 1e18))
    return 0;
  if (!init_tables(w, Ss, Se, quantval, dc_sizes, ac_sizes))
    return 0;

  if (num_dc_candidates > 0 && quantval[0] < 2048 && abs(*last_dc_val) <= 1024)
    dc_nodes = (dc_node *)malloc(num_blocks * sizeof(dc_node));

  for (bi = 0; bi < (int)num_blocks; bi += BATCH) {
    int n = MIN(BATCH, (int)num_blocks - bi), num_nodes;

    for (group = 0; group < GROUPS; group++) {
      int first = MIN(LANES * group, n - 1);

      square_coefs(w, group, src + bi + first, MIN(LANES, n - first),
                   lambda_num, lambda_den);
    }
    for (group = 0; group < GROUPS; group += 2)
      accumulate_zero_dist(w, group);
    num_nodes = list_nodes(w, n);

    if (dc_nodes != NULL &&
        !search_dc(w, dc_nodes + bi, src + bi, n, bi == 0, *last_dc_val,
                   num_dc_candidates)) {
      free(dc_nodes);
      dc_nodes = NULL;
    }

    load_nodes(w, num_nodes, src + bi);
    compute_candidates(w, num_nodes);
    choose_values(w, num_nodes);
    search(w, num_nodes, coef_blocks + bi, n);
  }

  if (dc_nodes != NULL) {
    int best = 0, i;

    for (i = 1; i < LANES; i++)
      if (w->dc_cost[i] < w->dc_cost[best])
        best = i;
    /* Rounding errors have been too high for leaving out candidates? */
    if (w->dc_cost[best] < 1048576.0f) {
      for (bi = num_blocks - 1; bi >= 0; bi--) {
        coef_blocks[bi][0] = (dc_nodes[bi].first + best) * dc_nodes[bi].sign;
        best = dc_nodes[bi].prev[best];
      }
      *last_dc_val = coef_blocks[num_blocks - 1][0];
      free(dc_nodes);
      return 2;
    }
    free(dc_nodes);
  }

  return 1;
}
