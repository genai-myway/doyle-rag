FROM public.ecr.aws/lambda/python:3.12
ENV HF_HOME=/tmp/huggingface XDG_CACHE_HOME=/tmp/.cache OMP_NUM_THREADS=2
COPY pyproject.toml ${LAMBDA_TASK_ROOT}/pyproject.toml
COPY src/ ${LAMBDA_TASK_ROOT}/src/
RUN python -m pip install --no-cache-dir --target "${LAMBDA_TASK_ROOT}" \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    "torch==2.10.0+cpu" "torchvision==0.25.0+cpu" "${LAMBDA_TASK_ROOT}[ingestion]"
CMD ["rag_service.lambda_handler.handler"]
