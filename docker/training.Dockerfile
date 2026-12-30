FROM python:3.12-slim

WORKDIR /understudy
ENV PYTHONPATH=/understudy
COPY training/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
