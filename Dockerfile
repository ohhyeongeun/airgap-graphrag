FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app AGR_DB=/data/agr.db
# 외부 패키지가 없으므로 pip 설치 단계 없이 소스만 복사한다.
COPY src/ /app/
RUN useradd --uid 10001 --no-create-home app && mkdir /data && chown 10001 /data
USER 10001
VOLUME /data
EXPOSE 8080
CMD ["sh", "-c", "python -m airgap_graphrag pipeline && exec python -m airgap_graphrag serve --host 0.0.0.0"]
