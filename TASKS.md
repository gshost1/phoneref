# Halo Hackathon — Tasks

**Deadline:** Dec 10, 2026, 2:59 PM PT / 11:59 PM CET

## Credits & Setup
- [ ] Redeem Mistral $100 + 2 months Vibe before **Dec 3**
- [ ] Track Nebius $100 (second batch **Dec 2**) and NVIDIA Brev (opens **Dec 3**)
- [ ] Follow up on Modal $200 batch, Baseten account review, White Circle $500 promo Discord ticket, and Lovable EUR code fix
- [ ] Decide when to create a GitHub repo and connect both `keysrs` and `Mac` clones (plus fork the official Halo competition repo)

## Scoping & Design
- [ ] Lock target model (e.g. `Inkling-2-Mini` 26B for Inkling track vs <=9B model)
- [ ] Lock phone-use accessibility-tree (no-vision) task, action schema, and tool-call efficiency metric
- [ ] Design eval suite (reproducible one-command runner, 3-seed stability, unseen-item generalization, general-capability regression check)
- [ ] Design dataset pipeline (reproducible generation/curation code + contamination checks)

## Training & Evaluation
- [ ] Run baseline eval on chosen base model
- [ ] Build & verify dataset pipeline
- [ ] Run Halo post-training (SFT / DPO / GRPO / KTO) on H100/H200/B200 credits with fixed seed and logged exact command
- [ ] Run base vs post-trained evals (3 seeds) + general-capability regression checks

## Submission Artifacts
- [ ] Publish checkpoint/adapter + model card on Hugging Face
- [ ] Publish dataset + generation code + dataset card on Hugging Face
- [ ] Build writeup (HF Space or Lovable) and draft X post
- [ ] Add `competition/submission.yaml` and `SUBMISSION.md` and push to public competition fork before cutoff
