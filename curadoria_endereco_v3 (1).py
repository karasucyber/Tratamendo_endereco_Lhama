import re
import json
import asyncio
import aiohttp
import unicodedata
import mysql.connector
from mysql.connector import pooling
from typing import Optional, Generator

DB_CONFIG = {
    "host": "192.168.0.13",
    "port": 3306,
    "user": "kaua.marques",
    "password": "K@ua#@20@#26",
    "database": "flex_dados",
}

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3"
OLLAMA_TIMEOUT = aiohttp.ClientTimeout(total=300)

DB_FETCH_BATCH_SIZE = 10_000
LLM_PROMPT_BATCH_SIZE = 40
ASYNC_CONCURRENCY = 5
DB_POOL_SIZE = 5

OLLAMA_MAX_RETRIES = 3
OLLAMA_BACKOFF_BASE = 2.0

RISK_LEVELS = {"Nenhum", "Baixo", "Médio", "Alto", "Crítico"}

_NORMALIZE_MAP = {
    "nenhum": "Nenhum",
    "baixo": "Baixo",
    "medio": "Médio",
    "medio risco": "Médio",
    "alto": "Alto",
    "alto risco": "Alto",
    "critico": "Crítico",
    "critico risco": "Crítico",
    "risco nenhum": "Nenhum",
    "risco baixo": "Baixo",
    "risco medio": "Médio",
    "risco alto": "Alto",
    "risco critico": "Crítico",
}

_RE_NOISE = re.compile(r'\b(JSP|HBR|NULL|NULO|TESTE|TEST|S\/N|SN|XX+|00+)\b', re.IGNORECASE)
_RE_GENERIC_CEP = re.compile(r'^\d{5}000$')
_RE_VALID_CEP = re.compile(r'^\d{8}$')
_RE_DIRTY_LOG = re.compile(r'\b(AV\s+AV|R\s+R|RUA\s+RUA|AL\s+AL|TV\s+TV)\b|\s{2,}', re.IGNORECASE)
_RE_AGGLUTINATED = re.compile(r'\b(QD?\s*\d+\s*LT?\s*\d+|QUADRA\s*\d+\s*LOTE\s*\d+)\b', re.IGNORECASE)
_RE_TRUNCATED = re.compile(r'^.{1,5}$')
_RE_DIGITS_ONLY = re.compile(r'\D')


def _sanitize_cep(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    digits = _RE_DIGITS_ONLY.sub('', str(raw))
    return digits if len(digits) == 8 else None


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize('NFKD', text)
    return ''.join(c for c in nfkd if not unicodedata.combining(c))


def normalize_risk(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    cleaned = _strip_accents(str(raw)).lower().strip()
    if cleaned in _NORMALIZE_MAP:
        return _NORMALIZE_MAP[cleaned]
    for key, value in _NORMALIZE_MAP.items():
        if key in cleaned:
            return value
    return None


def classify_regex(loc_cep: Optional[str], loc_logradouro: Optional[str], loc_num: Optional[str]) -> str:
    cep_raw = str(loc_cep or "").strip()
    logradouro = str(loc_logradouro or "").strip()
    numero = str(loc_num or "").strip()
    cep = _sanitize_cep(cep_raw)

    if not numero or numero.upper() in ("S/N", "SN", "0", "00", "000"):
        return "Crítico"
    if not cep or not logradouro:
        return "Crítico"
    if not _RE_VALID_CEP.match(cep):
        return "Crítico"

    is_generic = bool(_RE_GENERIC_CEP.match(cep))
    has_noise = bool(_RE_NOISE.search(logradouro))
    has_agglutinated = bool(_RE_AGGLUTINATED.search(logradouro))
    is_truncated = bool(_RE_TRUNCATED.match(logradouro))

    if is_generic and (has_noise or has_agglutinated or is_truncated):
        return "Alto"
    if is_generic:
        return "Médio"
    if _RE_DIRTY_LOG.search(logradouro):
        return "Baixo"
    return "Nenhum"


def _get_db_pool() -> pooling.MySQLConnectionPool:
    return pooling.MySQLConnectionPool(
        pool_name="curation_pool",
        pool_size=DB_POOL_SIZE,
        **DB_CONFIG,
    )


def _iter_keyset_batches(columns: list[str], batch_size: int) -> Generator[list[tuple], None, None]:
    conn = mysql.connector.connect(**DB_CONFIG)
    cursor = conn.cursor()
    last_id = 0
    cols = ", ".join(f"`{c}`" for c in columns)
    try:
        while True:
            cursor.execute(
                f"SELECT {cols} FROM `local` WHERE loc_id > %s ORDER BY loc_id ASC LIMIT %s",
                (last_id, batch_size),
            )
            rows = cursor.fetchall()
            if not rows:
                break
            last_id = rows[-1][0]
            yield rows
    finally:
        cursor.close()
        conn.close()


def _bulk_update(pool: pooling.MySQLConnectionPool, sql: str, records: list[tuple]) -> int:
    conn = pool.get_connection()
    cursor = conn.cursor()
    try:
        cursor.executemany(sql, records)
        conn.commit()
        return cursor.rowcount
    except mysql.connector.Error as err:
        conn.rollback()
        raise err
    finally:
        cursor.close()
        conn.close()


def run_phase_1(pool: pooling.MySQLConnectionPool) -> None:
    update_sql = "UPDATE `local` SET Curadoria_regex = %s WHERE loc_id = %s"
    total = 0

    for batch in _iter_keyset_batches(["loc_id", "loc_cep", "loc_logradouro", "loc_num"], DB_FETCH_BATCH_SIZE):
        records = [
            (classify_regex(row[1], row[2], row[3]), row[0])
            for row in batch
        ]
        total += _bulk_update(pool, update_sql, records)
        print(f"[Fase 1] Atualizados: {total}", end="\r", flush=True)

    print(f"\n[Fase 1] Concluída. Total: {total}")


def _build_llm_batch_prompt(items: list[dict]) -> str:
    payload_str = json.dumps(items, ensure_ascii=False)
    return f"""Você é um especialista em qualidade de dados de endereços brasileiros.
Analise o array de endereços abaixo e classifique o risco de não entrega de cada um.

Endereços:
{payload_str}

Regras de classificação:
- "Nenhum": CEP com 8 dígitos válido e logradouro limpo, sem ruídos.
- "Baixo": CEP válido, mas logradouro com sujeira como "AV AV", "R R" ou espaços duplos.
- "Médio": CEP genérico terminado em 000 (ex: 01310000).
- "Alto": CEP genérico E logradouro truncado, com ruídos sistêmicos (JSP, HBR) ou aglutinado (ex: QD 5 LT 10).
- "Crítico": Número ausente, CEP nulo/inválido, ou logradouro vazio.

Responda APENAS com um array JSON válido, sem texto extra, sem markdown, sem explicações.
Cada elemento deve conter exatamente: "loc_id" (inteiro) e "risco" (string com um dos 5 níveis).
Formato obrigatório: [{{"loc_id": <id>, "risco": "<nivel>"}}]
O array de saída deve ter exatamente {len(items)} elementos, na mesma ordem da entrada."""


async def _call_ollama(session: aiohttp.ClientSession, prompt: str) -> list[dict]:
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.0,
            "top_p": 0.9,
            "num_predict": 2048,
        },
    }

    last_exception = None

    for attempt in range(OLLAMA_MAX_RETRIES):
        try:
            async with session.post(OLLAMA_URL, json=payload) as resp:
                resp.raise_for_status()
                data = await resp.json(content_type=None)
                raw = data.get("response", "").strip()

                if not raw:
                    raise ValueError("Resposta vazia do modelo.")

                parsed = json.loads(raw)

                if not isinstance(parsed, list):
                    raise ValueError(f"Formato inesperado: {type(parsed)}")

                validated = []
                for item in parsed:
                    if not isinstance(item, dict):
                        continue
                    loc_id = item.get("loc_id")
                    raw_risco = item.get("risco")
                    risco = normalize_risk(raw_risco)
                    if loc_id is not None and risco is not None:
                        validated.append({"loc_id": int(loc_id), "risco": risco})

                return validated

        except (aiohttp.ClientError, json.JSONDecodeError, ValueError, KeyError) as exc:
            last_exception = exc
            if attempt < OLLAMA_MAX_RETRIES - 1:
                wait = OLLAMA_BACKOFF_BASE ** attempt
                await asyncio.sleep(wait)

    print(f"\n[LLM] Lote descartado após {OLLAMA_MAX_RETRIES} tentativas. Erro: {last_exception}")
    return []


async def _process_llm_db_batch(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    pool: pooling.MySQLConnectionPool,
    items: list[dict],
    update_sql: str,
) -> int:
    prompt = _build_llm_batch_prompt(items)
    async with semaphore:
        results = await _call_ollama(session, prompt)

    if not results:
        return 0

    records = [(r["risco"], r["loc_id"]) for r in results]
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _bulk_update, pool, update_sql, records)


async def _run_phase_2_async(pool: pooling.MySQLConnectionPool) -> None:
    update_sql = "UPDATE `local` SET Curadoria_Lhama = %s WHERE loc_id = %s"
    semaphore = asyncio.Semaphore(ASYNC_CONCURRENCY)
    total = 0

    connector = aiohttp.TCPConnector(limit=ASYNC_CONCURRENCY)
    async with aiohttp.ClientSession(timeout=OLLAMA_TIMEOUT, connector=connector) as session:
        for db_batch in _iter_keyset_batches(["loc_id", "loc_cep", "loc_logradouro", "loc_num"], DB_FETCH_BATCH_SIZE):
            items = [
                {
                    "loc_id": int(row[0]),
                    "loc_cep": str(row[1] or ""),
                    "loc_logradouro": str(row[2] or ""),
                    "loc_num": str(row[3] or ""),
                }
                for row in db_batch
            ]

            prompt_batches = [
                items[i:i + LLM_PROMPT_BATCH_SIZE]
                for i in range(0, len(items), LLM_PROMPT_BATCH_SIZE)
            ]

            tasks = [
                _process_llm_db_batch(session, semaphore, pool, pb, update_sql)
                for pb in prompt_batches
            ]

            results = await asyncio.gather(*tasks, return_exceptions=True)

            for r in results:
                if isinstance(r, int):
                    total += r

            print(f"[Fase 2] Atualizados: {total}", end="\r", flush=True)

    print(f"\n[Fase 2] Concluída. Total: {total}")


def run_phase_2(pool: pooling.MySQLConnectionPool) -> None:
    asyncio.run(_run_phase_2_async(pool))


def run_pipeline() -> None:
    pool = _get_db_pool()

    print("=" * 50)
    print("FASE 1 — Classificação via Regex (Keyset)")
    print("=" * 50)
    run_phase_1(pool)

    print()
    print("=" * 50)
    print("FASE 2 — Classificação via LLaMA (Async + Retry)")
    print("=" * 50)
    run_phase_2(pool)

    print()
    print("Pipeline concluído.")


if __name__ == "__main__":
    run_pipeline()
