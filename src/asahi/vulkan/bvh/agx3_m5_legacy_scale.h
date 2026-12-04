/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Use the reciprocal estimate only to locate an integer quotient. Its exact
 * 48-bit product/remainder gives round-to-nearest-even without shader f64 or
 * a general 64-bit division. A float/FMA refinement alone was insufficient
 * on the current M5 compiler path for some captured-envelope scale tests. */
uint
reciprocal_rte(float value)
{
   uint bits = floatBitsToUint(value);
   if ((bits & 0x80000000u) != 0 || (bits & 0x7fffffffu) == 0 ||
       (bits & 0x7f800000u) == 0x7f800000u)
      return 0x7f800000u;
   int exponent = int((bits >> 23) & 255u);
   uint mantissa = bits & 0x7fffffu;
   if (exponent != 0) {
      mantissa |= 0x800000u;
   } else {
      int shift = 23 - findMSB(mantissa);
      mantissa <<= shift;
      exponent = 1 - shift;
   }
   int result_exponent = max(253 - exponent, 0);
   if (result_exponent >= 255)
      return 0x7f800000u;
   int numerator_bit = result_exponent == 0 ? 299 - exponent : 47;
   uint64_t numerator = 1ul << numerator_bit;
   uint estimate_bits = floatBitsToUint(1.0 / float(mantissa));
   int estimate_exponent = int((estimate_bits >> 23) & 255u);
   uint estimate_mantissa = 0x800000u | (estimate_bits & 0x7fffffu);
   int estimate_shift = 150 - numerator_bit - estimate_exponent;
   /* An exact power-of-two mantissa has a reciprocal exponent one higher
    * than the other mantissas. Scale left in that case: a negative right
    * shift otherwise loses the estimate and makes correction take millions
    * of iterations (or wrap), hanging the envelope dispatch. */
   uint quotient = estimate_shift < 0
                      ? estimate_mantissa << uint(-estimate_shift)
                      : estimate_mantissa >> uint(estimate_shift);
   uint64_t product = uint64_t(mantissa) * uint64_t(quotient);
   while (product > numerator) {
      --quotient;
      product -= uint64_t(mantissa);
   }
   while (product + uint64_t(mantissa) <= numerator) {
      ++quotient;
      product += uint64_t(mantissa);
   }
   uint64_t twice_remainder = (numerator - product) * 2ul;
   if (twice_remainder > uint64_t(mantissa) ||
       (twice_remainder == uint64_t(mantissa) && (quotient & 1u) != 0))
      ++quotient;
   if (quotient == 0x1000000u) {
      quotient >>= 1;
      ++result_exponent;
   }
   return result_exponent == 0
             ? quotient
             : (uint(result_exponent) << 23) | (quotient & 0x7fffffu);
}

/* A point or axis-aligned line has zero surface area. Keep its exact bounds
 * and use a neutral scale. Clamp small positive areas so the reciprocal is
 * finite even when a nonzero area underflows in float32. */
uint
m5_envelope_scale(vec3 lo, vec3 hi)
{
   bvec3 collapsed = equal(lo, hi);
   if (uint(collapsed.x) + uint(collapsed.y) + uint(collapsed.z) >= 2u)
      return 0x3f800000u;

   precise vec3 extent = hi - lo;
   precise float xy = extent.x * extent.y;
   precise float xz = extent.x * extent.z;
   precise float yz = extent.y * extent.z;
   precise float area = (xy + xz) + yz;
   if (isnan(area) || isinf(area) || area < 0.0)
      return 0x7f800000u;
   return reciprocal_rte(max(area, uintBitsToFloat(0x00800000u)));
}
