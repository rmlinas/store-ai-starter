"""Offline demo of the catalogue mapping and review flow.

Uses only invented records and the FastAPI test client. No real store, API
credentials, external API calls, model downloads, or automated human approval.
The explicit reviewer steps below simulate a reviewer for this demo only.
"""
from fastapi.testclient import TestClient
from store_ai_starter import CatalogStore
from store_ai_starter.app import create_app

PRODUCTS = [
    {"external_id": "demo-101", "title": "Solar panel", "handle": "solar-panel",
     "description": "Portable 100 watt solar panel for camping and off-grid charging."},
    {"external_id": "demo-102", "title": "Battery", "handle": "battery",
     "description": "Rechargeable battery for a camping lantern."},
]

def main() -> None:
    catalog = CatalogStore()
    external_ids = {}
    for product in PRODUCTS:
        item = catalog.add(name=product["title"], slug=product["handle"],
                           description=product["description"], ai_generated=False)
        external_ids[item.id] = product["external_id"]

    app = create_app(api_key="demo-proposer", reviewer_api_key="demo-reviewer",
                     catalog=catalog)
    proposer = {"X-API-Key": "demo-proposer"}
    reviewer = {"X-API-Key": "demo-reviewer"}
    with TestClient(app) as client:
        for product in PRODUCTS:
            proposed = client.post("/documents", headers=proposer, json={
                "id": product["external_id"], "title": product["title"],
                "text": product["description"], "metadata": {"source": "synthetic"},
            })
            assert proposed.status_code == 202
            action_id = proposed.json()["action_id"]
            reviewed = client.get(f"/actions/{action_id}", headers=reviewer)
            assert reviewed.json()["payload"]["id"] == product["external_id"]
            assert client.post(f"/actions/{action_id}/approve", headers=reviewer).status_code == 200
        results = client.get("/search", headers=proposer, params={"q": "solar panel"}).json()
        assert results and results[0]["id"] == "demo-101"
        print("Search result:", results[0])

        plan = client.post("/agent/plan", headers=proposer, json={"command": "create a demo item"})
        assert plan.status_code == 200
        action_id = plan.json()["action_id"]
        assert client.post(f"/actions/{action_id}/approve", headers=proposer).status_code == 403
        preview = client.get(f"/actions/{action_id}", headers=reviewer).json()
        assert catalog.lookup("demo-item") is None
        print("Reviewer preview:", preview["payload"]["operations"])
        approved = client.post(f"/actions/{action_id}/approve", headers=reviewer)
        assert approved.status_code == 200 and catalog.lookup("demo-item") is not None
        assert client.post(f"/actions/{action_id}/approve", headers=reviewer).status_code == 409
        print("Approved synthetic change:", approved.json()["changes"])
        print("Existing local-to-external ID mapping:", external_ids)
        print("No real store was contacted.")

if __name__ == "__main__":
    main()
