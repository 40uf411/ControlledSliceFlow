Handoff snapshot for Opus (generated 2026-12-29)
================================================

Base of this branch: main @ 34b2dbd

1. Already merged & pushed on origin/main (34b2dbd):
   - feat/cond-finetune (Parts A-E + review fixes b8db694), merged at 3ec1539
   - 5 post-merge commits on main (046c076, e929680, ad913f8, 56e9448, 34b2dbd):
     * Runbook updated to run from main
     * check_unet_fast noise-floor gate
     * Empty --ckpt guard + cond_ft_env.sh
     * tools/diag_gn_bf16.py
     * Fix _normalize_cli_argv turning --foo-bar into __foo_bar

2. Unmerged / local-only changes captured on this branch (wip/unmerged-snapshot-for-opus):
   - Commit 1 (untracked local scripts from Nov-Dec):
     * generation/dflow_inpaint.py, dflow_tiling.py, dflow_porosity_check.py, memory_tests.py
       (Note: repo root also has 3 byte-identical local copies of dflow_*.py, omitted here)
     * backbone_study/b_anchor_probe.py, bench_channel_norm.py, bench_sdpa.py,
       inpaint_finetune.py, inpaint_finetune_A_e100.sh, measure_grad_ratio.py, test_followups.py
     * flow_matching/models/inpaint_cond.py (Nov 2-ch stem prototype; superseded by main's --cond)
     * export_checkpoints.sh, make_resume_command.py
     * (Local results/*.md and generation/RUNBOOK_dflow.md are intentionally excluded per local .gitignore)
   - Commit 2 (exact raw diffs in handoff_patches/):
     * stash_wip_nov_dec.patch: exact diff of stash@{0} ('wip-nov-dec-pre-cond-finetune', based on 2f57118):
       - backbone_study/gx_load_model.py (CSF_USE_SDPA, CSF_CHANNEL_NORM_IMPL env toggles)
       - flow_matching/models/backbones.py (chunked/fused ChannelNorm for B's 256^3 OOM,
         set_channel_norm_impl, and older inpaint_cond loader hook)
       - flow_matching/models/unet.py (older set_sdpa_attention helper; overlaps main's --unet-sdpa)
       - train.py (--export-every, --keep-only-latest-ckpt, --stop-after-epoch,
         --bb-norm-impl, Comet logging for loss_div/loss_dc_anchor/c_field_std/div_batch_spread/grad ratio)
     * backbone_study_unmerged.patch: 2 commits on origin/backbone-study not merged into main
       (fd9c52f gx_backbone search path, 4526293 analyze_epoch.sh + README)
     * local_gitignore.patch: local unstaged +*.md line in .gitignore