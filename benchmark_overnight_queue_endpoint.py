#!/usr/bin/env python3
"""
Benchmark script for the overnight queue ETD endpoint
Tests the /api/v1/etd/predict-overnight endpoint with various scenarios
"""

import requests
import time
import json
import csv
from datetime import datetime
from typing import List, Dict, Any

# Configuration
BASE_URL = "http://localhost:8000"
ENDPOINT = "/api/v1/etd/predict-overnight"

# Test scenarios
DESTINATIONS = [
    "tunis-main-station",
    "gafsa-main-station", 
    "sfax-main-station"
]

SEAT_SCENARIOS = [1, 2, 4, 8, 12]

def test_single_request(destination_id: str, seats_needed: int) -> Dict[str, Any]:
    """Test a single overnight ETD prediction request"""
    payload = {
        "destination_id": destination_id,
        "seats_needed": seats_needed
    }
    
    start_time = time.time()
    
    try:
        response = requests.post(f"{BASE_URL}{ENDPOINT}", json=payload, timeout=30)
        end_time = time.time()
        
        if response.status_code == 200:
            data = response.json()
            return {
                "success": True,
                "response_time": (end_time - start_time) * 1000,  # Convert to ms
                "etd_hours": data.get("etd_hours", 0),
                "etd_minutes": data.get("etd_hours", 0) * 60,
                "confidence": data.get("confidence", 0),
                "model_used": data.get("model_used", "unknown"),
                "queue_status": data.get("queue_status", "unknown"),
                "status_code": response.status_code
            }
        else:
            return {
                "success": False,
                "response_time": (end_time - start_time) * 1000,
                "error": f"HTTP {response.status_code}: {response.text}",
                "status_code": response.status_code
            }
            
    except requests.exceptions.RequestException as e:
        return {
            "success": False,
            "response_time": 0,
            "error": str(e),
            "status_code": 0
        }

def run_benchmark() -> List[Dict[str, Any]]:
    """Run comprehensive benchmark tests"""
    results = []
    
    print("🌙 Starting Overnight Queue ETD Benchmark")
    print("=" * 60)
    
    total_tests = len(DESTINATIONS) * len(SEAT_SCENARIOS)
    current_test = 0
    
    for destination in DESTINATIONS:
        for seats in SEAT_SCENARIOS:
            current_test += 1
            print(f"📊 Test {current_test}/{total_tests}: {destination} - {seats} seats")
            
            result = test_single_request(destination, seats)
            result.update({
                "destination": destination,
                "seats_needed": seats,
                "timestamp": datetime.now().isoformat()
            })
            
            results.append(result)
            
            # Add a small delay between requests
            time.sleep(0.1)
    
    return results

def analyze_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze benchmark results"""
    successful_results = [r for r in results if r["success"]]
    failed_results = [r for r in results if not r["success"]]
    
    if not successful_results:
        return {"error": "No successful requests"}
    
    # Calculate statistics
    response_times = [r["response_time"] for r in successful_results]
    etd_minutes = [r["etd_minutes"] for r in successful_results]
    confidences = [r["confidence"] for r in successful_results]
    
    analysis = {
        "total_requests": len(results),
        "successful_requests": len(successful_results),
        "failed_requests": len(failed_results),
        "success_rate": len(successful_results) / len(results) * 100,
        
        # Response time statistics
        "avg_response_time_ms": sum(response_times) / len(response_times),
        "min_response_time_ms": min(response_times),
        "max_response_time_ms": max(response_times),
        "std_response_time_ms": (sum((x - sum(response_times)/len(response_times))**2 for x in response_times) / len(response_times))**0.5,
        
        # ETD statistics
        "avg_etd_minutes": sum(etd_minutes) / len(etd_minutes),
        "min_etd_minutes": min(etd_minutes),
        "max_etd_minutes": max(etd_minutes),
        
        # Confidence statistics
        "avg_confidence": sum(confidences) / len(confidences),
        "min_confidence": min(confidences),
        "max_confidence": max(confidences),
        
        # Model usage
        "model_usage": {}
    }
    
    # Count model usage
    for result in successful_results:
        model = result["model_used"]
        analysis["model_usage"][model] = analysis["model_usage"].get(model, 0) + 1
    
    return analysis

def save_results(results: List[Dict[str, Any]], analysis: Dict[str, Any]):
    """Save results to CSV file"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"overnight_queue_benchmark_{timestamp}.csv"
    
    with open(filename, 'w', newline='') as csvfile:
        fieldnames = [
            'timestamp', 'destination', 'seats_needed', 'success', 
            'response_time', 'etd_hours', 'etd_minutes', 'confidence',
            'model_used', 'queue_status', 'status_code', 'error'
        ]
        
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for result in results:
            writer.writerow(result)
    
    print(f"💾 Results saved to: {filename}")
    return filename

def print_analysis(analysis: Dict[str, Any]):
    """Print analysis results"""
    print("\n📊 BENCHMARK ANALYSIS")
    print("=" * 60)
    
    if "error" in analysis:
        print(f"❌ {analysis['error']}")
        return
    
    print(f"📈 Total Requests: {analysis['total_requests']}")
    print(f"✅ Successful: {analysis['successful_requests']}")
    print(f"❌ Failed: {analysis['failed_requests']}")
    print(f"🎯 Success Rate: {analysis['success_rate']:.1f}%")
    
    print(f"\n⏱️  Response Time Statistics:")
    print(f"   Average: {analysis['avg_response_time_ms']:.2f} ms")
    print(f"   Min: {analysis['min_response_time_ms']:.2f} ms")
    print(f"   Max: {analysis['max_response_time_ms']:.2f} ms")
    print(f"   Std Dev: {analysis['std_response_time_ms']:.2f} ms")
    
    print(f"\n🌙 Overnight ETD Statistics:")
    print(f"   Average: {analysis['avg_etd_minutes']:.1f} minutes ({analysis['avg_etd_minutes']/60:.1f} hours)")
    print(f"   Min: {analysis['min_etd_minutes']:.1f} minutes ({analysis['min_etd_minutes']/60:.1f} hours)")
    print(f"   Max: {analysis['max_etd_minutes']:.1f} minutes ({analysis['max_etd_minutes']/60:.1f} hours)")
    
    print(f"\n🎯 Confidence Statistics:")
    print(f"   Average: {analysis['avg_confidence']:.3f}")
    print(f"   Min: {analysis['min_confidence']:.3f}")
    print(f"   Max: {analysis['max_confidence']:.3f}")
    
    print(f"\n🤖 Model Usage:")
    for model, count in analysis['model_usage'].items():
        percentage = (count / analysis['successful_requests']) * 100
        print(f"   {model}: {count} ({percentage:.1f}%)")
    
    # Performance evaluation
    print(f"\n🏆 Performance Evaluation:")
    if analysis['success_rate'] >= 95:
        print("   ✅ EXCELLENT - High success rate")
    elif analysis['success_rate'] >= 80:
        print("   ⚠️  GOOD - Acceptable success rate")
    else:
        print("   ❌ POOR - Low success rate")
    
    if analysis['avg_response_time_ms'] <= 100:
        print("   ✅ EXCELLENT - Fast response times")
    elif analysis['avg_response_time_ms'] <= 500:
        print("   ⚠️  GOOD - Acceptable response times")
    else:
        print("   ❌ POOR - Slow response times")
    
    # Overnight ETD realism evaluation (3-5 hours expected)
    avg_hours = analysis['avg_etd_minutes'] / 60
    if 3 <= avg_hours <= 5:
        print("   ✅ EXCELLENT - Realistic overnight ETD predictions")
    elif 2 <= avg_hours <= 6:
        print("   ⚠️  ACCEPTABLE - Overnight ETD predictions within reasonable range")
    else:
        print("   ❌ QUESTIONABLE - Overnight ETD predictions may need adjustment")

def run_performance_test():
    """Run a quick performance test with multiple rapid requests"""
    print("\n⚡ PERFORMANCE TEST - Rapid Requests")
    print("=" * 60)
    
    # Test rapid requests to the same endpoint
    rapid_results = []
    destination = DESTINATIONS[0]  # Use first destination
    seats = 2
    
    print(f"Testing rapid requests to {destination} with {seats} seats...")
    
    for i in range(10):
        result = test_single_request(destination, seats)
        rapid_results.append(result)
        print(f"  Request {i+1}: {result['response_time']:.1f}ms - {'✅' if result['success'] else '❌'}")
    
    successful_rapid = [r for r in rapid_results if r["success"]]
    if successful_rapid:
        avg_rapid_time = sum(r["response_time"] for r in successful_rapid) / len(successful_rapid)
        print(f"\n⚡ Rapid Test Results:")
        print(f"   Average Response Time: {avg_rapid_time:.1f}ms")
        print(f"   Success Rate: {len(successful_rapid)}/10 ({len(successful_rapid)*10}%)")

if __name__ == "__main__":
    try:
        # Check if service is running
        try:
            response = requests.get(f"{BASE_URL}/health", timeout=5)
            if response.status_code != 200:
                print("❌ Service is not responding properly")
                exit(1)
        except requests.exceptions.RequestException:
            print("❌ Service is not running. Please start the ETD service first.")
            print("   Run: python3 src/main.py --mode api --host 0.0.0.0 --port 8000")
            exit(1)
        
        # Run benchmark
        results = run_benchmark()
        analysis = analyze_results(results)
        
        # Save results
        save_results(results, analysis)
        
        # Print analysis
        print_analysis(analysis)
        
        # Run performance test
        run_performance_test()
        
        print(f"\n🎉 Overnight Queue Benchmark completed successfully!")
        
    except KeyboardInterrupt:
        print("\n⏹️  Benchmark interrupted by user")
    except Exception as e:
        print(f"\n❌ Benchmark failed: {e}")
        import traceback
        traceback.print_exc() 