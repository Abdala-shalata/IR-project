import os
import sys
import re
import json

# إجبار Spark يستخدم نفس نسخة Python الحالية في الـ Driver والـ Worker
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FOLDER = "project_dataset (Technology)"

# 1. اختيار فولدر الداتا (من الـ command line أو من السؤال ده)
if len(sys.argv) > 1:
    folder_path = sys.argv[1]
else:
    folder_path = input(f"Dataset folder (press Enter for '{DEFAULT_FOLDER}'): ").strip()
    if folder_path == "":
        folder_path = DEFAULT_FOLDER

# لو الفولدر مش موجود من مكان التشغيل نجرب جنب السكريبت
if not os.path.isdir(folder_path) and os.path.isdir(os.path.join(BASE_DIR, folder_path)):
    folder_path = os.path.join(BASE_DIR, folder_path)
folder_path = os.path.abspath(folder_path)

if not os.path.isdir(folder_path):
    print(f"Folder not found: {folder_path}")
    sys.exit(1)

txt_files = [f for f in os.listdir(folder_path) if f.lower().endswith(".txt")]
if len(txt_files) == 0:
    print(f"No .txt files found in: {folder_path}")
    sys.exit(1)

# 2. تشغيل Spark Session
spark = SparkSession.builder \
    .appName("IR_Positional_Index") \
    .master("local[1]") \
    .getOrCreate()

sc = spark.sparkContext
sc.setLogLevel("ERROR")

# 3. قراءة كل ملفات الـ .txt من الفولدر بواسطة Spark (اسم الملف بدون .txt هو الـ doc id)
files_rdd = sc.wholeTextFiles(os.path.join(folder_path, "*.txt"))

def make_doc(record):
    path, text = record
    doc_id = os.path.splitext(os.path.basename(path))[0]
    return (doc_id, text)

docs_rdd = files_rdd.map(make_doc)

# ترتيب المستندات ترتيب طبيعي (d2 قبل d10)
def natural_key(name):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", name)]

# 4. استخراج الكلمات ومواضعها (1-based)
def extract_positions(record):
    doc_id, text = record
    tokens = text.lower().split()
    return [(term, (doc_id, pos)) for pos, term in enumerate(tokens, start=1)]

term_doc_pos_rdd = docs_rdd.flatMap(extract_positions)

# 5. تجميع النتائج حسب الكلمة وترتيبها أبجدياً
grouped_rdd = term_doc_pos_rdd.groupByKey().sortByKey()

def format_posting_list(record):
    term, postings = record
    doc_map = {}
    for doc_id, pos in postings:
        doc_map.setdefault(doc_id, []).append(pos)

    sorted_docs = sorted(doc_map.items(), key=lambda x: natural_key(x[0]))
    for d, positions in sorted_docs:
        positions.sort()

    return (term, dict(sorted_docs))

positional_index = dict(grouped_rdd.map(format_posting_list).collect())
doc_ids = sorted(docs_rdd.keys().collect(), key=natural_key)

# 6. طباعة الجدول
print(f"{'Term':<15} | {'Document IDs and 1-based positions'}")
print("-" * 60)
for term, docs in positional_index.items():
    formatted_docs = "; ".join([f"{d}: {', '.join(map(str, pos))}" for d, pos in docs.items()])
    print(f"{term:<15} | {formatted_docs}")

# 7. حفظ الناتج لـ Part B (جنب السكريبت) + معلومات الداتا (الفولدر وأسماء المستندات)
with open(os.path.join(BASE_DIR, "positional_index.json"), "w", encoding="utf-8") as out_file:
    json.dump(positional_index, out_file, indent=4)

with open(os.path.join(BASE_DIR, "dataset_info.json"), "w", encoding="utf-8") as info_file:
    json.dump({"folder": folder_path, "doc_ids": doc_ids}, info_file, indent=4)

print(f"\nRead {len(doc_ids)} documents from: {folder_path}")
print("DONE! positional_index.json created successfully.")
spark.stop()
