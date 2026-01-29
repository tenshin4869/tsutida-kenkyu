import sys
print("Starting script...", flush=True)

try:
    import os
    import re
    import glob
    import numpy as np
    from docx import Document
    from openai import AzureOpenAI
    from dotenv import load_dotenv
    from sklearn.metrics.pairwise import cosine_similarity
    from tqdm import tqdm
    print("Imports successful.", flush=True)
except ImportError as e:
    print(f"Import Error: {e}", flush=True)
    sys.exit(1)

# Load environment variables
load_dotenv(".env.local")

# Initialize Azure OpenAI Client
try:
    client = AzureOpenAI(
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        api_version="2024-02-15-preview",
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"]
    )
    print("Azure OpenAI client initialized.", flush=True)
except Exception as e:
    print(f"Error initializing client: {e}", flush=True)
    sys.exit(1)

EMBEDDING_DEPLOYMENT = os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME", "text-embedding-3-large")

def get_embedding(text):
    if not text:
        return np.zeros(3072)
    try:
        response = client.embeddings.create(
            input=text,
            model=EMBEDDING_DEPLOYMENT
        )
        return response.data[0].embedding
    except Exception as e:
        print(f"Error getting embedding: {e}", flush=True)
        return np.zeros(3072)

def parse_docx(file_path):
    doc = Document(file_path)
    transcript_data = []
    current_time_sec = -1
    time_pattern = re.compile(r"^(\d{1,2}):(\d{2}):(\d{2})$")
    
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        match = time_pattern.match(text)
        if match:
            h, m, s = map(int, match.groups())
            current_time_sec = h * 3600 + m * 60 + s
            current_time_str = f"{h:02}:{m:02}:{s:02}"
        else:
            if current_time_sec != -1:
                transcript_data.append({
                    "time": current_time_sec,
                    "time_str": current_time_str,
                    "text": text
                })
    return transcript_data

def create_sliding_windows(transcript_data):
    chunks = []
    n = len(transcript_data)
    for i in range(n):
        prev_text = transcript_data[i-1]["text"] if i > 0 else ""
        curr_text = transcript_data[i]["text"]
        next_text = transcript_data[i+1]["text"] if i < n-1 else ""
        combined_text = f"{prev_text} {curr_text} {next_text}".strip()
        chunks.append({
            "time": transcript_data[i]["time"],
            "text": combined_text,
            "original_index": i
        })
    return chunks

def analyze_file(file_path):
    print(f"Processing: {os.path.basename(file_path)}", flush=True)
    try:
        data = parse_docx(file_path)
    except Exception as e:
        print(f"  Error parsing docx: {e}", flush=True)
        return None

    if not data:
        print("  Warning: No data found.", flush=True)
        return None
        
    chunks = create_sliding_windows(data)
    
    vectors_2_to_3 = []
    vectors_3_to_4 = []
    
    START_2_MIN = 120
    START_3_MIN = 180
    START_4_MIN = 240
    
    # Use tqdm for progress within file if many chunks
    for chunk in chunks:
        t = chunk["time"]
        if START_2_MIN <= t < START_3_MIN:
            v = get_embedding(chunk["text"])
            vectors_2_to_3.append(v)
        elif START_3_MIN <= t < START_4_MIN:
            v = get_embedding(chunk["text"])
            vectors_3_to_4.append(v)
            
    if not vectors_2_to_3 or not vectors_3_to_4:
        print("  Skipping: Insufficient data.", flush=True)
        return None
    
    # ベクトルの合成（和）
    vec1 = np.sum(vectors_2_to_3, axis=0).reshape(1, -1)
    vec2 = np.sum(vectors_3_to_4, axis=0).reshape(1, -1)
    
    similarity = cosine_similarity(vec1, vec2)[0][0]
    print(f"  Similarity: {similarity:.4f}", flush=True)
    
    return os.path.basename(file_path), similarity

def main():
    data_dir = "data"
    print(f"Searching for .docx files in {data_dir}...", flush=True)
    files = glob.glob(os.path.join(data_dir, "**", "*.docx"), recursive=True)
    
    if not files:
        print("No .docx files found.", flush=True)
        return

    print(f"Found {len(files)} files.", flush=True)
    results = []
    
    for f in tqdm(files, desc="Files"):
        res = analyze_file(f)
        if res:
            results.append(res)
            
    if results:
        report_path = "similarity_report_advanced.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("# 会話類似度レポート (拡張手法：スライディングウィンドウ + 平均ベクトル)\n\n")
            f.write("| ファイル名 | 類似度 |\n")
            f.write("| :--- | :---: |\n")
            for name, score in results:
                f.write(f"| {name} | {score:.4f} |\n")
    print("Done.", flush=True)

if __name__ == "__main__":
    main()
