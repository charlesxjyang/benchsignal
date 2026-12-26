"""An S3 client for public buckets (PMC Open Access)."""


def s3_client(anonymous: bool = True):
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    config = Config(max_pool_connections=64, retries={"max_attempts": 10, "mode": "adaptive"})
    if anonymous:
        config = config.merge(Config(signature_version=UNSIGNED))
    return boto3.client("s3", config=config)
