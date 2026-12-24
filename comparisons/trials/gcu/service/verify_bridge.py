"""Bridge six literal SSH actions to the verifier's private Unix socket."""
import asyncio
import json


async def run(session):
    writer = None
    try:
        reader, writer = await asyncio.open_unix_connection("/var/tmp/run-worker/verify-gcu-bus/verify.sock", limit=500000)
        writer.write((session.command+"\n").encode("ascii"))
        await writer.drain()
        payload = json.loads(await asyncio.wait_for(reader.readline(),185))
        if "error" in payload:
            raise RuntimeError(payload["error"])
        session.stdout.write(json.dumps(payload)+"\n")
        session.exit(0)
    except Exception as exc:
        session.stderr.write(str(exc)[:600]+"\n")
        session.exit(1)
    finally:
        if writer is not None:
            writer.close()
