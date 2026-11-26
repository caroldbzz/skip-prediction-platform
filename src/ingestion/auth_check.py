"""Autentica na Web API do Spotify e confirma que os endpoints do projeto respondem.

Uso:  python src/ingestion/auth_check.py
Na primeira execução abre o navegador para você autorizar o app; o token fica em .spotify_cache.
"""
from spotify_client import get_client


def main() -> None:
    sp = get_client()

    me = sp.current_user()
    print(f"Autenticado como: {me['display_name']} ({me['id']})")

    recent = sp.current_user_recently_played(limit=5)
    print("\nÚltimas 5 reproduções:")
    for item in recent["items"]:
        t = item["track"]
        print(f"  {item['played_at']}  {t['artists'][0]['name']} — {t['name']}")

    top = sp.current_user_top_artists(limit=5, time_range="short_term")
    print("\nTop 5 artistas (últimas ~4 semanas):")
    for a in top["items"]:
        print(f"  {a['name']}")

    saved = sp.current_user_saved_tracks(limit=1)
    print(f"\nMúsicas curtidas: {saved['total']}")
    print("\nTudo certo, a API está respondendo.")


if __name__ == "__main__":
    main()
