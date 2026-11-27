"""Ingestion job: pulls /me/player/recently-played and writes the raw response to the bronze layer.

Usage:  python src/ingestion/recently_played.py

- The API returns at most the last 50 plays, so the job must run often
  (at least daily, ideally every few hours).
- Keeps a cursor (timestamp of the most recent play already saved) in
  data/bronze/recently_played/_state.json and only asks for what came after it.
- Bronze = raw data: the JSON is saved exactly as the API returned it.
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
