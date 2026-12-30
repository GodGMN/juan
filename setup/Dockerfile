FROM python:3.12-slim
RUN pip install --no-cache-dir numpy==2.3.5 ml-dtypes==0.5.4 requests==2.32.5 safetensors==0.7.0
COPY setup/ /setup/
COPY qwen4/tokenizer.py /setup/tokenizer.py
ENV OPENBLAS_NUM_THREADS=2
ENTRYPOINT ["python", "-u", "/setup/install.py"]
