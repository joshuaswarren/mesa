/* Aurora AGX specific driconf options */

/* clang-format off */
DRI_CONF_SECTION_MISCELLANEOUS
   DRI_CONF_HEAP_MEMORY_PERCENT(1.0f)
   DRI_CONF_AURORA_NO_FP16(false)
   DRI_CONF_AURORA_HIDE_APPLE_RENDERER(false)
   /* LEGACY-ASAHI(2027-02-28): keep asahi_* option aliases during the transition. */
   DRI_CONF_ASAHI_NO_FP16(false)
   DRI_CONF_ASAHI_HIDE_APPLE_RENDERER(false)
DRI_CONF_SECTION_END
