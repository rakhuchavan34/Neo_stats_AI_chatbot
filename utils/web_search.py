import requests
from duckduckgo_search import DDGS
from config.config import SERPER_API_KEY, SEARCH_RESULTS_COUNT

def search_medical_information(query, provider="duckduckgo"):
    """
    Perform medical web search using different providers
    Enhanced for medical credibility
    """
    try:
        # Add medical credibility filters to query
        enhanced_query = f"{query} site:gov site:edu site:org medical research"
        
        if provider == "serper" and SERPER_API_KEY:
            return serper_medical_search(enhanced_query)
        else:
            return duckduckgo_medical_search(enhanced_query)
    except Exception as e:
        return f"Error performing medical web search: {str(e)}"

def duckduckgo_medical_search(query):
    """Search medical information using DuckDuckGo"""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(
                query, 
                max_results=SEARCH_RESULTS_COUNT,
                region='wt-wt',
                safesearch='moderate'
            ))
            
            formatted_results = []
            for result in results:
                # Prioritize credible medical sources
                if any(domain in result.get('href', '') for domain in ['.gov', '.edu', 'who.int', 'mayoclinic', 'webmd']):
                    credibility = " High"
                else:
                    credibility = " Medium"
                
                formatted_results.append({
                    'title': result.get('title', ''),
                    'snippet': result.get('body', ''),
                    'link': result.get('href', ''),
                    'credibility': credibility
                })
            
            return formatted_results
    except Exception as e:
        raise Exception(f"Medical web search error: {str(e)}")

def serper_medical_search(query):
    """Search using Serper API for medical information"""
    try:
        url = "https://google.serper.dev/search"
        payload = {
            "q": query,
            "num": SEARCH_RESULTS_COUNT
        }
        headers = {
            'X-API-KEY': SERPER_API_KEY,
            'Content-Type': 'application/json'
        }
        
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()
        
        data = response.json()
        results = []
        
        for organic in data.get('organic', []):
            # Credibility scoring
            if any(domain in organic.get('link', '') for domain in ['.gov', '.edu', 'who.int']):
                credibility = "🔬 High"
            elif any(domain in organic.get('link', '') for domain in ['mayoclinic', 'webmd', 'healthline']):
                credibility = " Medium"
            else:
                credibility = "General"
            
            results.append({
                'title': organic.get('title', ''),
                'snippet': organic.get('snippet', ''),
                'link': organic.get('link', ''),
                'credibility': credibility
            })
        
        return results
    except Exception as e:
        raise Exception(f"Serper medical search error: {str(e)}")

def format_web_search_results(search_results):
    """Format web search results for medical context"""
    if not search_results or isinstance(search_results, str):
        return ""
    
    formatted_results = "\n\n **Latest Medical Research:**\n"
    for i, result in enumerate(search_results, 1):
        formatted_results += f"\n**{result['credibility']} - {result['title']}:**\n"
        formatted_results += f"{result['snippet']}\n"
        formatted_results += f"*Source: {result['link']}*\n"
    
    return formatted_results