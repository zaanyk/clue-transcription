import runpod
from whisper_engine import get_model, transcribe_job


def handler(job):
    job_input = job["input"]
    if job_input.get("warmup"):
        return {"ready": True}
    return transcribe_job(job_input)


if __name__ == "__main__":
    # Before taking jobs, so that the first call does not wait for the model.
    try:
        get_model()
    except Exception as exc:
        # The job itself tries again and reports the error.
        print(f"Model preload failed: {exc}")
    runpod.serverless.start({"handler": handler})
