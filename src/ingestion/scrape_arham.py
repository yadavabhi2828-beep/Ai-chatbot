import requests
from bs4 import BeautifulSoup
import json
import time
from urllib.parse import urljoin, urlparse

def scrape_arham_full():
    base_url = "https://www.arhamphysio.com/"
    start_url = base_url
    
    # Configuration
    output_file = "arham_full_data.json"
    max_pages = float('inf')  # Unlimited pages
    
    # State
    visited = set()
    queue = [start_url]
    all_data = []
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    }

    print(f"Starting crawl of {base_url}")
    print(f"Max pages set to: {max_pages}")
    
    pages_crawled = 0
    
    while queue and pages_crawled < max_pages:
        url = queue.pop(0)
        
        if url in visited:
            continue
            
        visited.add(url)
        pages_crawled += 1
        
        print(f"[{pages_crawled}/{max_pages}] Scraping: {url}")
        
        try:
            response = requests.get(url, headers=headers, timeout=10)
            if response.status_code != 200:
                print(f"  Failed with status {response.status_code}")
                continue
                
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract Data
            page_data = {
                "url": url,
                "title": soup.title.string.strip() if soup.title else "No Title",
                "headings": [],
                "body_text": []
            }
            
            # Headings
            for tag in soup.find_all(['h1', 'h2', 'h3']):
                text = tag.get_text(strip=True)
                if text:
                    page_data["headings"].append(text)
            
            # Body Text (all paragraphs)
            for p in soup.find_all('p'):
                text = p.get_text(strip=True)
                if text:
                    page_data["body_text"].append(text)
            
            all_data.append(page_data)
            
            # Find new links
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                full_url = urljoin(url, href)
                parsed_url = urlparse(full_url)
                
                # Filter for internal links only
                if parsed_url.netloc == urlparse(base_url).netloc:
                    # Clean the URL (remove query params and fragments for better de-duplication)
                    clean_url = full_url.split('#')[0].split('?')[0]
                    
                    if clean_url not in visited and clean_url not in queue:
                        queue.append(clean_url)
                        
            # Be polite
            time.sleep(1)
            
        except Exception as e:
            print(f"  Error scraping {url}: {e}")

    # Save to file
    print(f"\nCrawl complete (or max pages reached).")
    print(f"Saving {len(all_data)} pages to {output_file}...")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_data, f, indent=4, ensure_ascii=False)
        
    print("Done!")

if __name__ == "__main__":
    scrape_arham_full()
