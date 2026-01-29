
import os
import re
import glob
import numpy as np
from docx import Document
from openai import AzureOpenAI
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

# Load environment variables
load_dotenv(".env.local")

# Initialize Azure OpenAI Client
client = AzureOpenAI(
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    api_version="2024-02-15-preview",
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"]
)

EMBEDDING_DEPLOYMENT = os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME", "text-embedding-3-large")

def get_embedding(text):
    if not text:
        return np.zeros(3072) # text-embedding-3-large dimension is 3072 by default
    
    # Text-embedding models usually have a token limit. 
    # For a very long transcript, we might need to chunk it. 
    # text-embedding-3-large max tokens is 8191.
    # We'll truncate blindly for now if it's extremely long, 
    # but 3 mins of speech is unlikely to exceed 8k tokens (~6000 words).
    
    try:
        response = client.embeddings.create(
            input=text,
            model=EMBEDDING_DEPLOYMENT
        )
        return response.data[0].embedding
    except Exception as e:
        print(f"Error getting embedding: {e}")
        return np.zeros(3072)

def parse_docx(file_path):
    doc = Document(file_path)
    
    transcript_data = []
    
    current_time_sec = -1
    
    # Regex for timestamp HH:MM:SS
    time_pattern = re.compile(r"^(\d{1,2}):(\d{2}):(\d{2})$")
    
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
            
        # Check if line is a timestamp
        match = time_pattern.match(text)
        if match:
            h, m, s = map(int, match.groups())
            current_time_sec = h * 3600 + m * 60 + s
            current_time_str = f"{h:02}:{m:02}:{s:02}"
        else:
            # It's content
            if current_time_sec != -1:
                transcript_data.append({
                    "time": current_time_str,
                    "text": text
                })
                
    return transcript_data

def analyze_file(file_path):
    print(f"Processing: {file_path}")
    
    data = parse_docx(file_path)
    
    text_2_to_3_min = []
    text_3_to_4_min = []
    
    # 2-3 mins: 120s <= t < 180s
    # 3-4 mins: 180s <= t < 240s
    START_2_MIN = 120
    START_3_MIN = 180
    START_4_MIN = 240
    
    for item in data:
        # Convert "HH:MM:SS" back to seconds
        h, m, s = map(int, item["time"].split(':'))
        seconds = h * 3600 + m * 60 + s
        
        if START_2_MIN <= seconds < START_3_MIN:
            text_2_to_3_min.append(item["text"])
        elif START_3_MIN <= seconds < START_4_MIN:
            text_3_to_4_min.append(item["text"])
            
    str_seg1 = " ".join(text_2_to_3_min)
    str_seg2 = " ".join(text_3_to_4_min)
    
    print(f"  Length 2-3min: {len(str_seg1)} chars")
    print(f"  Length 3-4min: {len(str_seg2)} chars")
    
    if not str_seg1.strip() or not str_seg2.strip():
        print("  Skipping: Insufficient data for comparison in one of the segments.")
        return None
        
    emb_seg1 = get_embedding(str_seg1)
    emb_seg2 = get_embedding(str_seg2)
    
    # Reshape for sklearn
    emb_seg1 = np.array(emb_seg1).reshape(1, -1)
    emb_seg2 = np.array(emb_seg2).reshape(1, -1)
    
    similarity = cosine_similarity(emb_seg1, emb_seg2)[0][0]
    
    print(f"  Similarity (Cos): {similarity:.4f}")
    print("-" * 30)
    
    return os.path.basename(file_path), similarity

def main():
    data_dir = "data"
    files = glob.glob(os.path.join(data_dir, "**", "*.docx"), recursive=True)
    
    if not files:
        print("No .docx files found in data directory.")
        return
        
    results = []
    
    for f in files:
        res = analyze_file(f)
        if res:
            results.append(res)
            
    # Generate Markdown Report
    if results:
        report_path = "similarity_report.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("# Transcript Similarity Report (2-3m vs 3-4m)\n\n")
            f.write("| Filename | Similarity |\n")
            f.write("| :--- | :---: |\n")
            
            for filename, score in results:
                f.write(f"| {filename} | {score:.4f} |\n")
                
        print(f"\nReport generated: {report_path}")

if __name__ == "__main__":
    main()
