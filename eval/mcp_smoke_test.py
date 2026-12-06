import asyncio, json, sys
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).resolve().parent.parent / "server" / "app.py"


def _out(res):
    return res.structured_content or json.loads(res.content[0].text)


async def main():
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = [t.name for t in tools.tools]
            print("tools:", names)
            assert {"dataset_stats", "query_metadata", "get_patient_lesions",
                    "predict_lesion", "patient_outlier_score"} <= set(names)
            calls = [("dataset_stats", {}),
                     ("query_metadata", {"group_by": "sex"}),
                     ("get_patient_lesions", {"patient_id": "IP_7279968"}),
                     ("predict_lesion", {"image_name": "ISIC_2637011"}),
                     ("patient_outlier_score", {"patient_id": "IP_7279968"})]
            for name, args in calls:
                out = _out(await session.call_tool(name, args))
                if name == "get_patient_lesions":
                    out = {k: out[k] for k in ("patient_id", "n_lesions", "sites")}
                print(f"{name}: {json.dumps(out)[:300]}")
    print("smoke test passed")

asyncio.run(main())
