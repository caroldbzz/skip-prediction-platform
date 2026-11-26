"""Job de ingestão: puxa /me/player/recently-played e grava a resposta bruta na camada bronze.

Uso:  python src/ingestion/recently_played.py

- A API devolve no máximo as últimas 50 reproduções, então o job precisa rodar
  com frequência (pelo menos 1x por dia, idealmente a cada poucas horas).
- Guarda um cursor (timestamp da reprodução mais recente já salva) em
  data/bronze/recently_played/_state.json e só pede o que veio depois dele.
- Bronze = dado cru: o JSON é salvo como veio da API, sem transformação.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from spotify_client import get_client

BRONZE_DIR = Path("data/bronze/recently_played")
STATE_FILE = BRONZE_DIR / "_state.json"


def load_cursor() -> int | None:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())["after_ms"]
    return None


def save_cursor(after_ms: int) -> None:
    STATE_FILE.write_text(json.dumps({"after_ms": after_ms}))


def played_at_ms(item: dict) -> int:
    ts = datetime.fromisoformat(item["played_at"].replace("Z", "+00:00"))
    return int(ts.timestamp() * 1000)


def main() -> None:
    BRONZE_DIR.mkdir(parents=True, exist_ok=True)
    sp = get_client()

    after = load_cursor()
    resp = sp.current_user_recently_played(limit=50, after=after)
    items = resp["items"]

    if not items:
        print("Nenhuma reprodução nova desde a última execução.")
        return

    now = datetime.now(timezone.utc)
    out_dir = BRONZE_DIR / f"ingestion_date={now:%Y-%m-%d}"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"{now:%H%M%S}.json"
    payload = {"ingested_at": now.isoformat(), "after_ms": after, "response": resp}
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    save_cursor(max(played_at_ms(i) for i in items))
    print(f"{len(items)} reproduções novas salvas em {out_file}")
    if len(items) == 50:
        print("Aviso: veio o máximo (50). Pode ter havido reproduções perdidas; rode o job com mais frequência.")


if __name__ == "__main__":
    main()
