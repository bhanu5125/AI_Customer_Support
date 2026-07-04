"""
Test Script for the Customer Support Resolution System
Tests the API endpoints with sample tickets.
"""

import asyncio
import json
import httpx


BASE_URL = "http://localhost:8000"


async def test_health():
    """Test the health endpoint."""
    async with httpx.AsyncClient() as client:
        response = await client.get(f"{BASE_URL}/health")
        print("Health Check:")
        print(json.dumps(response.json(), indent=2))
        return response.status_code == 200


async def test_resolve_ticket(ticket_data: dict, test_name: str):
    """Test the resolve-ticket endpoint."""
    print(f"\n{'='*60}")
    print(f"Test: {test_name}")
    print("="*60)
    print(f"Input: {ticket_data['ticket_text'][:100]}...")
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            f"{BASE_URL}/resolve-ticket",
            json=ticket_data
        )
        
        if response.status_code == 200:
            result = response.json()
            
            print(f"\n✅ Ticket ID: {result['ticket_id']}")
            print(f"📋 Classification:")
            print(f"   - Category: {result['classification']['category']}")
            print(f"   - Severity: {result['classification']['severity']}")
            print(f"   - Urgency: {result['classification']['urgency']}")
            print(f"   - Confidence: {result['classification']['confidence']:.2f}")
            
            print(f"\n📚 Knowledge Retrieved: {result['knowledge_used']['total_found']} items")
            
            print(f"\n📊 Quality Assessment:")
            print(f"   - Quality Score: {result['quality_assessment']['quality_score']:.2f}")
            print(f"   - Completeness: {result['quality_assessment']['completeness_score']:.2f}")
            
            print(f"\n🎯 Resolution: {result['resolution_status'].upper()}")
            
            if result['quality_assessment'].get('escalation_reason'):
                print(f"   Reason: {result['quality_assessment']['escalation_reason']}")
            
            print(f"\n⏱️  Processing Time: {result['processing_time_ms']:.2f}ms")
            
            print(f"\n📝 Response Preview:")
            response_preview = result['final_response'][:300]
            print(f"   {response_preview}...")
            
            return result
        else:
            print(f"❌ Error: {response.status_code}")
            print(response.text)
            return None


async def run_tests():
    """Run all test cases."""
    print("\n" + "="*60)
    print("AI Customer Support Resolution System - Test Suite")
    print("="*60)
    
    # Test health
    print("\n1. Testing Health Endpoint...")
    healthy = await test_health()
    if not healthy:
        print("❌ Server not healthy. Make sure the server is running.")
        return
    print("✅ Server is healthy")
    
    # Test cases
    test_cases = [
        {
            "name": "Login Issue - High Priority",
            "data": {
                "ticket_text": "I cannot log into my account. I've tried resetting my password twice but still getting 'invalid credentials' error. This is urgent as I have a presentation in 2 hours!",
                "priority": "high",
                "customer_id": "CUST-12345"
            }
        },
        {
            "name": "Billing Dispute",
            "data": {
                "ticket_text": "I was charged $49.99 yesterday but I canceled my subscription last month on November 15th. Please refund this charge immediately.",
                "priority": "high",
                "category": "billing",
                "customer_id": "CUST-67890"
            }
        },
        {
            "name": "Performance Issue",
            "data": {
                "ticket_text": "The application has been extremely slow for the past 3 days. Pages take over 30 seconds to load. I've tried Chrome and Firefox, cleared cache, but the problem persists.",
                "priority": "medium",
                "customer_id": "CUST-11111"
            }
        },
        {
            "name": "Critical Data Loss",
            "data": {
                "ticket_text": "URGENT: All my project files are GONE! I had 6 months of work and critical client deliverables. This is a disaster - I need immediate help!",
                "priority": "critical",
                "customer_id": "CUST-99999"
            }
        },
        {
            "name": "Feature Request - Low Priority",
            "data": {
                "ticket_text": "Would be nice to have dark mode in the dashboard. It would reduce eye strain during night work sessions.",
                "priority": "low",
                "category": "feature_request"
            }
        }
    ]
    
    results = []
    for test_case in test_cases:
        result = await test_resolve_ticket(test_case["data"], test_case["name"])
        results.append({
            "name": test_case["name"],
            "success": result is not None,
            "resolution": result.get("resolution_status") if result else None
        })
    
    # Summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    for r in results:
        status = "✅" if r["success"] else "❌"
        resolution = r["resolution"].upper() if r["resolution"] else "FAILED"
        print(f"{status} {r['name']}: {resolution}")


if __name__ == "__main__":
    print("Starting tests...")
    print("Make sure the server is running: uvicorn app.main:app --reload")
    asyncio.run(run_tests())
