# Pushing to the Hub

You run these. I do not handle write tokens, and you should not paste one into a chat window.

## One time

```bash
pip install huggingface_hub
hf auth login
```

Create a **fine-grained** token at https://huggingface.co/settings/tokens scoped to write on
your own repos, rather than a classic write-all token.

## Push

```bash
cd hf_dataset
hf repo create surface-code-syndromes --repo-type dataset
hf upload surface-code-syndromes . . --repo-type dataset
```

`hf upload` handles the large parquet files over LFS automatically. Total is about 100MB.

## Before you announce it

- [ ] Replace `<your-username>` in the README usage block with your actual namespace
- [ ] Check the dataset viewer renders all three splits
- [ ] Confirm the CC-BY attribution to Google Quantum AI survived the upload. This is a
      licence condition, not a courtesy.
- [ ] Decide whether the author name is "Diego F. Valencia" or "Diego Felipe Martinez
      Valencia". Your CV, Hugging Face profile and GitHub currently disagree, and recruiters
      follow these links.

## Verify

```bash
python -c "
from datasets import load_dataset
ds = load_dataset('<your-username>/surface-code-syndromes')
print(ds)
"
```
