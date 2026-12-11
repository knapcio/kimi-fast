# kimi_switches.mk — switch helpers shared by ../Makefile and prefill_v7/Makefile.
#
# KIMI_DEFAULT_ON_SWITCHES: build switches whose header default is 1 (the configuration measured for v1.5.1, then the
# v1.5.2 additions from KIMI_L2_PF_WIDE on, then the v1.6.0 additions from KIMI_REPL_HEAD_DEMOTE on;
# KIMI_MLA_MIRROR_FIRST_TOKENS is a value, 2304 since v1.5.2, KIMI_MLA_MIRROR_CAPACITY_TOKENS one, 32768 with
# KIMI_MLA_MIRROR_COMPACT since v1.6.0 and 16384 without it, and KIMI_TURBO_DECODE_DYNK_FIXED_LEVEL one, -1 (adaptive)
# since v1.6.0).
# KIMI_VISION builds image input in; it serves images only with a vision.kimi pack (include/kimi_vision_switch.h).
# Each stays overridable with -D<NAME>=0; the defaults themselves live in the switch's own header (docs/internals.md,
# "Default build switches"; docs/v151-switches.md for the startup agreement). The --turbo switches among them
# (KIMI_TURBO_*) act only with --turbo.
KIMI_DEFAULT_ON_SWITCHES := \
	KIMI_MLA_SMEM_PITCH17 KIMI_MLA_KEY_TILES KIMI_DSA_KEY_REGS KIMI_DSA_SCORE_TREE KIMI_UNION_BITMAP \
	KIMI_KDA_LINEAR_FAST KIMI_DSPARK_KV_ONE_CALL KIMI_DSPARK_GQA_TILED KIMI_DSPARK_EPILOGUE_FUSED \
	KIMI_PREFILL_DOWN_TRANSPOSED KIMI_KDA_DECODE_OPT KIMI_PREFILL_KDA_SMEM_OPT \
	KIMI_C1_RESIDUAL_FUSED KIMI_C1_SHORT_UNFUSED KIMI_DSPARK_SHORTLIST_MERGE KIMI_DSA_GLOBAL_THRESHOLD \
	KIMI_LONGCTX_CTRL_SLIM KIMI_MLA_LOCAL_MIRROR KIMI_IRLS_SHORT_PRIOR \
	KIMI_TURBO_CMS_WIDE KIMI_TURBO_BATCH_EDV KIMI_TURBO_PREFILL_FP8 KIMI_TURBO_MLA_TC KIMI_TURBO_DSA_TC \
	KIMI_TURBO_KDA_FP16 \
	KIMI_L2_PF_WIDE KIMI_WIDE_DECODE_FAST KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS KIMI_PREFILL_KDA_L2 \
	KIMI_STATIC_ROW_FUSE \
	KIMI_REPL_HEAD_DEMOTE KIMI_PARTIAL_TIP_CACHE KIMI_COALESCE_COLD_PREFIX KIMI_PREFILL_DSA_THRESH \
	KIMI_TURBO_DECODE_DYNK KIMI_TURBO_EDV_SPECIAL_GUARD KIMI_MLA_MIRROR_COMPACT KIMI_VISION KIMI_WIDE_COPY_ADAPTIVE

# Every default-on switch off, with the v1.5.0 estimator (no short-prompt prior, first refit after 100 steps): the
# v1.5.0 configuration of these switches, for A/B builds. make 'EXTRA_CXXFLAGS=$(KIMI_ALL_OFF_FLAGS)'
KIMI_ALL_OFF_FLAGS := $(foreach s,$(KIMI_DEFAULT_ON_SWITCHES),-D$(s)=0) -DKIMI_IRLS_FIRST_REFIT=0

# $(call kimi_switch_on,NAME) is 1 when switch NAME is on in this build: the last -DNAME, -DNAME=<v> or -UNAME in
# EXTRA_CXXFLAGS wins (also spelled "-D NAME=<v>"), on means -DNAME or -DNAME=1, and without any of them (or after
# -UNAME, which leaves the header default) the switch has its default (on for KIMI_DEFAULT_ON_SWITCHES). Used only to
# add switch-specific test targets and objects.
kimi_empty :=
kimi_space := $(kimi_empty) $(kimi_empty)
kimi_flag_words = $(subst -U$(kimi_space),-U,$(subst -D$(kimi_space),-D,$(strip $(EXTRA_CXXFLAGS))))
kimi_switch_last = $(lastword $(filter -D$(1) -D$(1)=% -U$(1),$(kimi_flag_words)))
kimi_switch_on = $(if $(filter -D$(1) -D$(1)=% ,$(call kimi_switch_last,$(1))),$(if $(filter -D$(1) -D$(1)=1,$(call kimi_switch_last,$(1))),1),$(if $(filter $(1),$(KIMI_DEFAULT_ON_SWITCHES)),1))
