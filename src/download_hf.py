from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="donghia/viet_name_dataset",
    repo_type="dataset",
    local_dir=r"D:\ballot\dataset",
    allow_patterns=[
        "images/*",
        "train_annotation.txt",
        "val_annotation.txt",
        "test_annotation.txt",
    ],
    max_workers=2,
)