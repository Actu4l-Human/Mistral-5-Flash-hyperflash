# Orbit exports the registered recipe against a Hub-shaped view containing only verified files.
model_export_plan() {
  local relative="models--${PINNED_MODEL//\//--}/snapshots/$PINNED_REVISION"
  snapshot="$hub/$relative"
  verified_hub="$HF_CACHE/hyperflare-$STACK_NAME/verified"
  view="$verified_hub/$relative"
  orbit_recipe=$orbit_alias
  export_args=(--expert-scale-compression csf --prefill-chunk-size "$PREFILL_CHUNK_SIZE")
  if [[ $COMPILE_FORWARDS == 0 ]]; then
    export_args+=(--no-compile)
  else
    export_args+=(--compile-workers 1)
  fi
  if [[ $PACK_LM_HEAD == 1 ]]; then
    export_args+=(--lm-head-quantization bf12)
  fi
  if [[ $MTP_DRAFT_TOKENS == 0 ]]; then
    export_args+=(--no-mtp)
  else
    export_args+=(--mtp-draft-tokens "$MTP_DRAFT_TOKENS" --include-no-mtp)
  fi
  if [[ $VISION == 0 ]]; then
    export_args+=(--language-model-only)
  else
    export_args+=(--image-concurrency 1)
  fi
}

model_dry_run_notes() {
  log "Would verify $PINNED_MODEL@$PINNED_REVISION in $snapshot (HF_HUB_OFFLINE=$HF_HUB_OFFLINE)"
  log "Would use the verified Hub at $verified_hub on rank zero and join one peer"
}

model_verify_assets() {
  local status=0 files
  local -a assets
  "${checkpoint[@]}" verify "$snapshot" "$view" || status=$?
  [[ $status == 1 ]] || return "$status"
  files=$("${checkpoint[@]}" --list-files) || return
  mapfile -t assets <<< "$files"
  download "$PINNED_MODEL" "$PINNED_REVISION" "${assets[@]}" || return
  "${checkpoint[@]}" verify "$snapshot" "$view"
}

model_kernel_cache() {
  local suffix=
  if [[ $ORDERED_DSA == 1 ]]; then suffix=-ordered-v2; fi
  printf 'kernels-%s-tp2%s\n' "${STACK_RELEASE//./}" "$suffix"
}
