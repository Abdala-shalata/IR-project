import os

# 1. مسار الفولدر اللي فيه الـ 10 ملفات
folder_path = os.path.join(os.path.dirname(__file__), "project_dataset (Technology)")

# قاموس (Dictionary) هنخزن فيه رقم المستند والكلمات اللي جواه
documents = {}

# 2. هنلف على الملفات من 1 لـ 10 بالترتيب
for doc_id in range(1, 11):
    file_name = f"d{doc_id}.txt"
    file_path = os.path.join(folder_path, file_name)
    
    # فتح الملف وقراءة النص اللي جواه
    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()
        
        # تطبيق قواعد المشروع: تحويل لـ lowercase وتقسيم بالمسافات
        tokens = text.lower().split()
        
        # تخزين الكلمات في القاموس برقم المستند
        documents[doc_id] = tokens

# 3. طباعة النتيجة للتأكد إن القراءة تمت صح
for doc_id, tokens in documents.items():
    print(f"Document {doc_id}: {tokens}")