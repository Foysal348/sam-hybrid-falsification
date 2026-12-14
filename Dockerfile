# Environment of run 1 (docs/LOR_PROMPT_S1.txt)
FROM python:3.12-slim
RUN pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir numpy==2.2.6 scipy==1.15.3
WORKDIR /work
COPY falsify/ falsify/
COPY results/ results/
# Re-applies the pre-registered rule to the 215 stored runs
CMD ["python", "falsify/sam_bench.py", "--mode", "verdict", "--out", "results/run1"]
