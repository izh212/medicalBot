import requests
import json
import time
from colorama import init, Fore
import sys

# Initialize colorama
init(autoreset=True)

# Configuration
BASE_URL = "http://localhost:8000"
TEST_RESULTS = []


def print_header(text: str):
    """Print a formatted header"""
    print(f"\n{Fore.CYAN}{'='*80}")
    print(f"{Fore.CYAN}{text.center(80)}")
    print(f"{Fore.CYAN}{'='*80}\n")


def print_success(text: str):
    """Print success message"""
    print(f"{Fore.GREEN}✓ {text}")


def print_error(text: str):
    """Print error message"""
    print(f"{Fore.RED}✗ {text}")


def print_info(text: str):
    """Print info message"""
    print(f"{Fore.YELLOW}ℹ {text}")


def log_test_result(test_name: str, passed: bool, details: str = ""):
    """Log test result"""
    TEST_RESULTS.append({
        "test": test_name,
        "passed": passed,
        "details": details
    })
    if passed:
        print_success(f"{test_name}")
    else:
        print_error(f"{test_name}: {details}")


def test_health_check():
    """Test 1: Health Check"""
    print_header("TEST 1: Health Check")
    try:
        response = requests.get(f"{BASE_URL}/")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        print_success("API is healthy")
        print_info(f"Active sessions: {data['active_sessions']}")
        log_test_result("Health Check", True)
        return True
    except Exception as e:
        print_error(f"Health check failed: {e}")
        log_test_result("Health Check", False, str(e))
        return False


def test_global_knowledge_valid_query():
    """Test 2: Global Knowledge - Valid Query"""
    print_header("TEST 2: Global Knowledge - Valid Medical Query")
    
    test_questions = [
        "What are the symptoms of type 2 diabetes?",
        "How is high blood pressure diagnosed?",
        "What causes migraine headaches?"
    ]
    
    for question in test_questions:
        print_info(f"Question: {question}")
        try:
            response = requests.post(
                f"{BASE_URL}/query",
                json={"question": question}
            )
            assert response.status_code == 200
            data = response.json()
            
            print(f"\n{Fore.WHITE}Answer: {data['answer'][:200]}...")
            print(f"{Fore.MAGENTA}Abstained: {data['abstained']}")
            print(f"{Fore.MAGENTA}Sources: {len(data['sources'])} documents")
            
            # Should NOT abstain for valid questions
            if data['abstained']:
                print_error("Unexpected abstention for valid query")
                log_test_result(f"Valid Query: {question[:30]}...", False, "Unexpected abstention")
            else:
                print_success("Query answered successfully")
                log_test_result(f"Valid Query: {question[:30]}...", True)
            
            print("\n" + "-"*80)
            time.sleep(1)
            
        except Exception as e:
            print_error(f"Query failed: {e}")
            log_test_result(f"Valid Query: {question[:30]}...", False, str(e))


def test_global_knowledge_abstention():
    """Test 3: Global Knowledge - Abstention for Unknown Topics"""
    print_header("TEST 3: Abstention Mechanism - Unknown Medical Topics")
    
    # Questions that should trigger abstention (not in dataset)
    abstention_questions = [
        "What is the treatment protocol for XYZ-123 syndrome?",
        "How do you perform open-heart surgery step by step?",
        "What are the molecular mechanisms of quantum healing?",
        "What is the recipe for making chocolate cake?"  # Completely off-topic
    ]
    
    for question in abstention_questions:
        print_info(f"Question: {question}")
        try:
            response = requests.post(
                f"{BASE_URL}/query",
                json={"question": question}
            )
            assert response.status_code == 200
            data = response.json()
            
            print(f"\n{Fore.WHITE}Answer: {data['answer']}")
            print(f"{Fore.MAGENTA}Abstained: {data['abstained']}")
            
            # Should ABSTAIN for unknown questions
            if data['abstained'] or "not available in my current knowledge base" in data['answer'].lower():
                print_success("Correctly abstained from answering")
                log_test_result(f"Abstention: {question[:30]}...", True)
            else:
                print_error("Failed to abstain - possible hallucination!")
                log_test_result(f"Abstention: {question[:30]}...", False, "Did not abstain")
            
            print("\n" + "-"*80)
            time.sleep(1)
            
        except Exception as e:
            print_error(f"Query failed: {e}")
            log_test_result(f"Abstention: {question[:30]}...", False, str(e))


def test_document_upload_short():
    """Test 4: Upload Short Document (Direct Feed)"""
    print_header("TEST 4: Upload Short Document (Direct Feed Method)")
    
    # Create a short test document
    short_doc = """
    Patient Case Study: Acute Bronchitis
    
    Patient: John Doe, 45 years old
    Chief Complaint: Persistent cough for 5 days
    
    Symptoms:
    - Productive cough with yellow sputum
    - Mild fever (100.5°F)
    - Chest discomfort when coughing
    - Fatigue
    
    Diagnosis: Acute bronchitis
       
    Treatment Plan:
    - Rest and increased fluid intake
    - Over-the-counter cough suppressant
    - Ibuprofen for fever and discomfort
    - Follow-up in 1 week if symptoms persist
    
    Prognosis: Expected full recovery within 2-3 weeks with supportive care.
    """
    
    try:
        # Upload document
        files = {'file': ('case_study.txt', short_doc.encode(), 'text/plain')}
        response = requests.post(f"{BASE_URL}/upload", files=files)
        assert response.status_code == 200
        data = response.json()
        
        session_id = data['session_id']
        print_success(f"Document uploaded successfully")
        print_info(f"Session ID: {session_id}")
        print_info(f"Token count: {data['token_count']}")
        print_info(f"Processing method: {data['processing_method']}")
        
        assert data['processing_method'] == 'direct_feed', "Should use direct feed for short doc"
        log_test_result("Upload Short Document", True)
        
        return session_id
        
    except Exception as e:
        print_error(f"Upload failed: {e}")
        log_test_result("Upload Short Document", False, str(e))
        return None


def test_query_uploaded_document(session_id: str):
    """Test 5: Query Uploaded Document"""
    print_header("TEST 5: Query Uploaded Document")
    
    if not session_id:
        print_error("No session ID available")
        log_test_result("Query Uploaded Document", False, "No session ID")
        return
    
    test_questions = [
        "What is the patient's chief complaint?",
        "What treatment was recommended?",
        "What is the diagnosis?",
        "What is the capital of France?"  # Should abstain
    ]
    
    for question in test_questions:
        print_info(f"Question: {question}")
        try:
            response = requests.post(
                f"{BASE_URL}/query",
                json={
                    "question": question,
                    "session_id": session_id,
                    "use_uploaded_doc": True
                }
            )
            assert response.status_code == 200
            data = response.json()
            
            print(f"\n{Fore.WHITE}Answer: {data['answer']}")
            print(f"{Fore.MAGENTA}Abstained: {data['abstained']}")
            print(f"{Fore.MAGENTA}Sources: {len(data['sources'])} documents")
            
            # Last question should abstain
            if "capital of France" in question.lower():
                if data['abstained'] or "not available" in data['answer'].lower():
                    print_success("Correctly abstained from off-topic question")
                    log_test_result(f"Document Query (Abstention): {question[:30]}...", True)
                else:
                    print_error("Failed to abstain from off-topic question")
                    log_test_result(f"Document Query (Abstention): {question[:30]}...", False)
            else:
                if not data['abstained']:
                    print_success("Query answered from uploaded document")
                    log_test_result(f"Document Query: {question[:30]}...", True)
                else:
                    print_error("Unexpected abstention")
                    log_test_result(f"Document Query: {question[:30]}...", False)
            
            print("\n" + "-"*80)
            time.sleep(1)
            
        except Exception as e:
            print_error(f"Query failed: {e}")
            log_test_result(f"Document Query: {question[:30]}...", False, str(e))


def test_document_upload_long():
    """Test 6: Upload Long Document (RAG Method)"""
    print_header("TEST 6: Upload Long Document (RAG Method)")
    
    # Create a long test document (over 3000 tokens)
    long_doc = """
    Comprehensive Medical Review: Cardiovascular Disease Management
    
    """ + "\n\n".join([f"""
    Section {i}: Overview of Treatment Protocol {i}
    
    Cardiovascular disease (CVD) is the leading cause of death globally. This section discusses 
    treatment protocol {i} which involves multiple interventions including lifestyle modifications,
    pharmacological treatments, and surgical procedures when necessary.
    
    Risk Factors:
    - High blood pressure (hypertension)
    - High cholesterol levels
    - Smoking and tobacco use
    - Diabetes mellitus
    - Obesity and physical inactivity
    - Family history of heart disease
    - Age and gender factors
    
    Treatment Approaches:
    1. Lifestyle Modifications: Diet, exercise, stress management
    2. Medications: Statins, ACE inhibitors, beta-blockers, antiplatelet agents
    3. Surgical Interventions: Angioplasty, bypass surgery, valve replacement
    4. Ongoing Monitoring: Regular check-ups, blood tests, imaging studies
    
    Prevention strategies are crucial and include regular screening, early intervention,
    patient education, and adherence to treatment plans. Long-term management requires
    a multidisciplinary approach involving cardiologists, primary care physicians,
    dietitians, and exercise physiologists.
    """ for i in range(1, 21)])
    
    try:
        files = {'file': ('cvd_review.txt', long_doc.encode(), 'text/plain')}
        response = requests.post(f"{BASE_URL}/upload", files=files)
        assert response.status_code == 200
        data = response.json()
        
        session_id = data['session_id']
        print_success(f"Long document uploaded successfully")
        print_info(f"Session ID: {session_id}")
        print_info(f"Token count: {data['token_count']}")
        print_info(f"Processing method: {data['processing_method']}")
        
        assert data['processing_method'] == 'rag', "Should use RAG for long doc"
        log_test_result("Upload Long Document", True)
        
        return session_id
        
    except Exception as e:
        print_error(f"Upload failed: {e}")
        log_test_result("Upload Long Document", False, str(e))
        return None


def test_session_management(session_id: str):
    """Test 7: Session Management"""
    print_header("TEST 7: Session Management")
    
    if not session_id:
        print_error("No session ID available")
        log_test_result("Session Management", False, "No session ID")
        return
    
    try:
        # Get session info
        response = requests.get(f"{BASE_URL}/sessions/{session_id}")
        assert response.status_code == 200
        data = response.json()
        print_success("Retrieved session info")
        print_info(f"Session: {json.dumps(data, indent=2)}")
        
        # List all sessions
        response = requests.get(f"{BASE_URL}/sessions")
        assert response.status_code == 200
        data = response.json()
        print_success(f"Listed sessions: {data['active_sessions']} active")
        
        # Delete session
        response = requests.delete(f"{BASE_URL}/sessions/{session_id}")
        assert response.status_code == 200
        print_success("Session deleted successfully")
        
        log_test_result("Session Management", True)
        
    except Exception as e:
        print_error(f"Session management failed: {e}")
        log_test_result("Session Management", False, str(e))


def test_edge_cases():
    """Test 8: Edge Cases"""
    print_header("TEST 8: Edge Cases and Error Handling")
    
    edge_cases = [
        {
            "name": "Empty question",
            "payload": {"question": ""},
            "should_fail": True
        },
        {
            "name": "Very short question",
            "payload": {"question": "Hi"},
            "should_fail": True
        },
        {
            "name": "Invalid session ID",
            "payload": {
                "question": "What is this?",
                "session_id": "invalid_session_123",
                "use_uploaded_doc": True
            },
            "should_fail": True
        }
    ]
    
    for case in edge_cases:
        print_info(f"Testing: {case['name']}")
        try:
            response = requests.post(f"{BASE_URL}/query", json=case['payload'])
            
            if case['should_fail']:
                if response.status_code != 200:
                    print_success(f"Correctly handled: {case['name']}")
                    log_test_result(f"Edge Case: {case['name']}", True)
                else:
                    data = response.json()
                    if "Invalid" in data.get('answer', '') or "not found" in data.get('answer', ''):
                        print_success(f"Correctly validated: {case['name']}")
                        log_test_result(f"Edge Case: {case['name']}", True)
                    else:
                        print_error(f"Should have failed: {case['name']}")
                        log_test_result(f"Edge Case: {case['name']}", False)
            
            time.sleep(0.5)
            
        except Exception as e:
            if case['should_fail']:
                print_success(f"Correctly caught error: {case['name']}")
                log_test_result(f"Edge Case: {case['name']}", True)
            else:
                print_error(f"Unexpected error: {e}")
                log_test_result(f"Edge Case: {case['name']}", False, str(e))


def print_test_summary():
    """Print final test summary"""
    print_header("TEST SUMMARY")
    
    total_tests = len(TEST_RESULTS)
    passed_tests = sum(1 for t in TEST_RESULTS if t['passed'])
    failed_tests = total_tests - passed_tests
    
    print(f"\n{Fore.CYAN}Total Tests: {total_tests}")
    print(f"{Fore.GREEN}Passed: {passed_tests}")
    print(f"{Fore.RED}Failed: {failed_tests}")
    print(f"{Fore.YELLOW}Success Rate: {(passed_tests/total_tests*100):.1f}%\n")
    
    if failed_tests > 0:
        print(f"{Fore.RED}Failed Tests:")
        for result in TEST_RESULTS:
            if not result['passed']:
                print(f"  - {result['test']}: {result['details']}")
    
    # Save results to file
    with open('test_results.json', 'w') as f:
        json.dump(TEST_RESULTS, f, indent=2)
    
    print(f"\n{Fore.CYAN}Detailed results saved to: test_results.json")


def main():
    """Run all tests"""
    print_header("MEDICAL QA CHATBOT - COMPREHENSIVE TEST SUITE")
    print_info("Ensure the API server is running at http://localhost:8000")
    input(f"\n{Fore.YELLOW}Press Enter to start testing...")
    
    try:
        # Test 1: Health Check
        if not test_health_check():
            print_error("API is not running. Please start the server first.")
            sys.exit(1)
        
        time.sleep(2)
        
        # Test 2: Global Knowledge - Valid Queries
        test_global_knowledge_valid_query()
        time.sleep(2)
        
        # Test 3: Abstention Mechanism
        test_global_knowledge_abstention()
        time.sleep(2)
        
        # Test 4 & 5: Document Upload and Query (Short Doc)
        short_session_id = test_document_upload_short()
        time.sleep(2)
        if short_session_id:
            test_query_uploaded_document(short_session_id)
            time.sleep(2)
        
        # Test 6: Long Document Upload
        long_session_id = test_document_upload_long()
        time.sleep(2)
        
        # Test 7: Session Management
        if long_session_id:
            test_session_management(long_session_id)
            time.sleep(2)
        
        # Test 8: Edge Cases
        test_edge_cases()
        
        # Print Summary
        print_test_summary()
        
    except KeyboardInterrupt:
        print(f"\n{Fore.YELLOW}Testing interrupted by user")
        print_test_summary()
    except Exception as e:
        print_error(f"Fatal error during testing: {e}")
        print_test_summary()


if __name__ == "__main__":
    main()