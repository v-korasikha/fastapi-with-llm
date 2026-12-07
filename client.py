import argparse
import json
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main() -> int:
    parser = argparse.ArgumentParser(description="Send a message to the chat API.")
    parser.add_argument("message", help="The message to send")
    parser.add_argument(
        "--url",
        default=os.getenv("CHAT_API_URL", "http://127.0.0.1:8000"),
        help="Base URL of the chat API (default: %(default)s)",
    )
    args = parser.parse_args()

    request = Request(
        f"{args.url.rstrip('/')}/chat",
        data=json.dumps({"message": args.message}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=60) as response:
            result = json.loads(response.read())
    except HTTPError as error:
        try:
            detail = json.loads(error.read()).get("detail", str(error))
        except (json.JSONDecodeError, AttributeError):
            detail = str(error)
        print(f"API returned HTTP {error.code}: {detail}", file=sys.stderr)
        return 1
    except (URLError, TimeoutError) as error:
        print(f"Could not reach the chat API: {error}", file=sys.stderr)
        return 1
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        print(f"Chat API returned invalid JSON: {error}", file=sys.stderr)
        return 1

    message = result.get("response") if isinstance(result, dict) else None
    if not isinstance(message, str):
        print("Chat API response is missing a string 'response' field.", file=sys.stderr)
        return 1

    print(message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
