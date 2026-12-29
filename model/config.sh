# Sourced by scripts/config.sh on the controller and during tool installation.
export FLARE_PROFILE=${FLARE_PROFILE:-unbound}
case $FLARE_PROFILE in
  unbound) manifest=model/checkpoint.json; orbit_alias=mistral5-flash-unbound ;;
  control) manifest=model/control.json; orbit_alias=mistral5-flash-pruned-mxfp4 ;;
  *) die 'FLARE_PROFILE must be unbound or control' ;;
esac
export ORDERED_DSA=${ORDERED_DSA-0} FLASH_EXPERIMENT=${FLASH_EXPERIMENT-}
case $FLASH_EXPERIMENT in
  ''|moe-v1|state-v1|short-v1|embed-v1|mx-v1) ;;
  *) die 'FLASH_EXPERIMENT must be empty or one of moe-v1, state-v1, short-v1, embed-v1, mx-v1' ;;
esac
case $ORDERED_DSA in
  0) recipe_variant=${FLASH_EXPERIMENT:-default} ;;
  1) [[ -z $FLASH_EXPERIMENT ]] || die 'ORDERED_DSA and FLASH_EXPERIMENT cannot be combined'
     recipe_variant=ordered-v2 ;;
  *) die 'ORDERED_DSA must be 0 or 1' ;;
esac
exporter_component="exporter-$STACK_RELEASE-$recipe_variant"
if [[ $recipe_variant != default ]]; then orbit_alias+="-$recipe_variant"; fi
checkpoint=("$launcher_python" -IB tools/checkpoint.py --manifest "$manifest")
{
  IFS= read -r PINNED_MODEL
  IFS= read -r PINNED_REVISION
} < <("${checkpoint[@]}" --print-pin) || die "cannot read $manifest"
export PINNED_MODEL PINNED_REVISION
export FLARE_CLUSTER=${FLARE_CLUSTER:-sparks}
[[ $FLARE_CLUSTER =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die 'invalid FLARE_CLUSTER'
export FLARE_BIN=${FLARE_BIN:-$STACK_TOOLS/flare-$STACK_RELEASE/flare}
[[ $FLARE_BIN == /* ]] || die 'FLARE_BIN must be an absolute path'
export PARALLEL=${PARALLEL:-1}
export MTP_DRAFT_TOKENS=${MTP_DRAFT_TOKENS:-0} VISION=${VISION:-0}
export COMPILE_FORWARDS=${COMPILE_FORWARDS:-1}
[[ $COMPILE_FORWARDS == 0 || $COMPILE_FORWARDS == 1 ]] || die 'COMPILE_FORWARDS must be 0 or 1'
[[ $MTP_DRAFT_TOKENS =~ ^[0-7]$ ]] || die 'MTP_DRAFT_TOKENS must be 0–7'
[[ $VISION == 0 || $VISION == 1 ]] || die 'VISION must be 0 or 1'
if [[ $VISION == 1 ]]; then
  export PREFILL_CHUNK_SIZE=${PREFILL_CHUNK_SIZE:-4096}
  [[ $PREFILL_CHUNK_SIZE == 3136 || $PREFILL_CHUNK_SIZE == 4096 ]] || die 'VISION=1 requires PREFILL_CHUNK_SIZE=3136 or 4096 for the 3080-token image envelope'
else
  export PREFILL_CHUNK_SIZE=${PREFILL_CHUNK_SIZE:-512}
fi
case $PREFILL_CHUNK_SIZE in 512|1024|2048|3136|4096) ;; *) die 'PREFILL_CHUNK_SIZE must be 512, 1024, 2048, 3136 or 4096' ;; esac
export PACK_LM_HEAD=${PACK_LM_HEAD:-0}
[[ $PACK_LM_HEAD == 0 || $PACK_LM_HEAD == 1 ]] || die 'PACK_LM_HEAD must be 0 or 1'
if [[ -n ${ORBIT_DRAFT_LIMIT:-} ]]; then
  [[ $ORBIT_DRAFT_LIMIT =~ ^[0-7]$ && $ORBIT_DRAFT_LIMIT -le $MTP_DRAFT_TOKENS ]] ||
    die 'ORBIT_DRAFT_LIMIT exceeds the exported MTP depth'
  export ORBIT_DRAFT_LIMIT
fi
# The launch floor applies to the resident core. Ignition separately admits the larger export plan.
export ORBIT_MIN_AVAILABLE_GIB=104
if [[ $VISION == 1 && $MTP_DRAFT_TOKENS != 0 ]]; then
  # The combined core needs 105.6 GiB on rank zero and more on rank one.
  export ORBIT_MIN_AVAILABLE_GIB=106
fi
export SERVED_NAME=${SERVED_NAME:-$STACK_NAME-$FLARE_PROFILE}
if [[ ${1:-} != start ]]; then
  [[ $PARALLEL =~ ^[1-9]$ ]] || die "PARALLEL must be 1–$stack_max_parallel"
  CORE_MARKER=$("$launcher_python" -IB model/launch.py) || die 'cannot resolve core marker'
  export CORE_MARKER
fi
