# Upload of the dataset

The dataset is published at [Bauxitiego/surface-code-syndromes](https://huggingface.co/datasets/Bauxitiego/surface-code-syndromes). In order to upload a new version,
log in once and run the following command from this folder:

```bash
pip install huggingface_hub
hf auth login
hf upload Bauxitiego/surface-code-syndromes . . --repo-type dataset
```

The three parquet files have a total size of about 100 MB. After the upload, the three splits should be visible in the dataset viewer. The attribution to Google Quantum AI
has to be kept in the card, because it is required by the CC BY 4.0 license.
