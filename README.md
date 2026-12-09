# Tenth Man

![Tenth Man](tenthman-graphic-final.webp)

**Tenth Man** is our entry in the **ft-inkling** track of the White Circle Halo Competition.

Tenth Man is a LoRA fine-tune of Inkling-2-Mini, trained with Halo, that audits a git diff against the spec it was supposed to implement and grades every spec criterion MET, PARTIAL, or MISSING. It was trained on 200 synthetic spec/diff/verdict rows whose labels exist by construction: honest rows are real diffs, and cheat rows are the same diffs with exactly one deliberate corner cut, such as a dropped hunk, a deleted function, or an inverted condition. On 200 held-out rows built the same way from FastAPI, a repository the model never saw, it grades 87.5% of rows exactly right, against 66.5% for the base model.

- Writeup: https://huggingface.co/spaces/AIArch242/tenth-man-writeup
- Model: [AIArch242/tenthman-v1](https://huggingface.co/AIArch242/tenthman-v1)
- Submission summary: [competition/SUBMISSION.md](competition/SUBMISSION.md)

---

Brian Guy · Space City, Texas
