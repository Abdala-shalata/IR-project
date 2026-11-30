import os
import subprocess
import sys
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

# ⚠️ لو اسم ملف part 2 عندك مختلف، عدله في السطر اللي جاي
import part2_retrieval_ranking as ir

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_DIR = os.path.join(BASE_DIR, "project_dataset (Technology)")
PART1_SCRIPT = os.path.join(BASE_DIR, "part1_spark_index.py")  # عدل الاسم لو مختلف

class IRSearchApp:
    def __init__(self, root):
        self.root = root
        self.root.title("PySpark Information Retrieval Engine - Helwan University")
        self.root.geometry("880x620")
        self.root.configure(bg="#f4f6f9")

        # فولدر الداتا الحالي (اللي اتبنى منه الـ index) واسم المستند بيتقرا منه
        self.dataset_dir = ir.dataset_folder if ir.dataset_folder else DEFAULT_DATASET_DIR

        # --- الهيدر ---
        header_frame = tk.Frame(root, bg="#1e293b", pady=15)
        header_frame.pack(fill="x")

        tk.Label(
            header_frame,
            text="Information Retrieval Search Engine (Positional Index & TF-IDF)",
            font=("Segoe UI", 15, "bold"),
            fg="white",
            bg="#1e293b"
        ).pack()

        tk.Label(
            header_frame,
            text="Supports Phrase Queries, Boolean AND, and Boolean AND NOT",
            font=("Segoe UI", 10),
            fg="#94a3b8",
            bg="#1e293b"
        ).pack(pady=(2, 0))

        # --- شريط البحث ---
        search_frame = tk.Frame(root, bg="#f4f6f9", pady=15, padx=20)
        search_frame.pack(fill="x")

        self.query_var = tk.StringVar()
        self.search_entry = ttk.Entry(search_frame, textvariable=self.query_var, font=("Segoe UI", 12))
        self.search_entry.pack(side="left", fill="x", expand=True, ipady=5, padx=(0, 10))
        self.search_entry.bind("<Return>", lambda event: self.run_search())

        search_btn = tk.Button(
            search_frame,
            text="Search",
            font=("Segoe UI", 11, "bold"),
            bg="#2563eb",
            fg="white",
            activebackground="#1d4ed8",
            activeforeground="white",
            relief="flat",
            padx=20,
            pady=5,
            cursor="hand2",
            command=self.run_search
        )
        search_btn.pack(side="left", padx=(0, 8))

        spark_btn = tk.Button(
            search_frame,
            text="Rebuild Index (PySpark)",
            font=("Segoe UI", 10, "bold"),
            bg="#059669",
            fg="white",
            activebackground="#047857",
            activeforeground="white",
            relief="flat",
            padx=12,
            pady=6,
            cursor="hand2",
            command=self.rebuild_index
        )
        spark_btn.pack(side="left")

        # --- اختيار فولدر الداتا ونوع الـ Query (Mode) ---
        options_frame = tk.Frame(root, bg="#f4f6f9", padx=20)
        options_frame.pack(fill="x", pady=(0, 8))

        folder_btn = tk.Button(
            options_frame,
            text="Choose Dataset Folder...",
            font=("Segoe UI", 10, "bold"),
            bg="#7c3aed",
            fg="white",
            activebackground="#6d28d9",
            activeforeground="white",
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
            command=self.choose_folder
        )
        folder_btn.pack(side="left", padx=(0, 10))

        self.folder_var = tk.StringVar(value=f"Dataset: {os.path.basename(self.dataset_dir)} ({ir.N} docs)")
        tk.Label(options_frame, textvariable=self.folder_var, font=("Segoe UI", 9), bg="#f4f6f9", fg="#475569").pack(side="left", padx=(0, 15))

        tk.Label(options_frame, text="Mode:", font=("Segoe UI", 9, "bold"), bg="#f4f6f9", fg="#475569").pack(side="left", padx=(0, 5))
        self.mode_var = tk.StringVar(value="Auto")
        mode_box = ttk.Combobox(options_frame, textvariable=self.mode_var, values=["Auto", "Phrase", "AND", "AND NOT"], state="readonly", width=10)
        mode_box.pack(side="left")

        # --- أزرار التجربة السريعة (Presets) ---
        presets_frame = tk.Frame(root, bg="#f4f6f9", padx=20)
        presets_frame.pack(fill="x", pady=(0, 10))

        tk.Label(presets_frame, text="Quick Queries:", font=("Segoe UI", 9, "bold"), bg="#f4f6f9", fg="#475569").pack(side="left", padx=(0, 8))

        sample_queries = [
            "machine learning",
            "data science",
            "machine learning AND data science",
            "machine learning AND NOT data science"
        ]
        for q in sample_queries:
            btn = tk.Button(
                presets_frame,
                text=q,
                font=("Segoe UI", 9),
                bg="#e2e8f0",
                fg="#1e293b",
                relief="flat",
                padx=8,
                pady=3,
                cursor="hand2",
                command=lambda text=q: self.set_and_search(text)
            )
            btn.pack(side="left", padx=4)

        # --- شريط الحالة (Query Type & Count) ---
        self.status_var = tk.StringVar(value="Ready. Enter a query or click a quick query above.")
        status_label = tk.Label(root, textvariable=self.status_var, font=("Segoe UI", 10, "italic"), bg="#f4f6f9", fg="#334155", anchor="w", padx=20)
        status_label.pack(fill="x", pady=(0, 5))

        # --- جدول النتائج ---
        table_frame = tk.Frame(root, padx=20)
        table_frame.pack(fill="both", expand=True)

        columns = ("rank", "doc_id", "similarity", "positions")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=8)
        self.tree.heading("rank", text="Rank")
        self.tree.heading("doc_id", text="Document ID")
        self.tree.heading("similarity", text="Cosine Similarity")
        self.tree.heading("positions", text="Matched Positions / Ranges")

        self.tree.column("rank", width=70, anchor="center")
        self.tree.column("doc_id", width=130, anchor="center")
        self.tree.column("similarity", width=160, anchor="center")
        self.tree.column("positions", width=440, anchor="w")

        style = ttk.Style()
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))
        style.configure("Treeview", font=("Segoe UI", 10), rowheight=26)

        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self.on_select_doc)

        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscroll=scrollbar.set)
        scrollbar.pack(side="right", fill="y")

        # --- مربع عرض محتوى المستند المختار ---
        preview_frame = tk.Frame(root, bg="#f4f6f9", padx=20, pady=12)
        preview_frame.pack(fill="both", expand=True)

        self.preview_label = tk.Label(preview_frame, text="Document Content Preview (Click any row above to read):", font=("Segoe UI", 10, "bold"), bg="#f4f6f9", fg="#1e293b", anchor="w")
        self.preview_label.pack(fill="x", pady=(0, 4))

        self.doc_text = tk.Text(preview_frame, height=6, font=("Consolas", 10), bg="white", fg="#0f172a", wrap="word", relief="solid", bd=1, padx=10, pady=8)
        self.doc_text.pack(fill="both", expand=True)
        self.doc_text.config(state="disabled")

    def set_and_search(self, query_text):
        self.query_var.set(query_text)
        self.run_search()

    def run_search(self):
        query = self.query_var.get().strip()
        if not query:
            messagebox.showwarning("Input Required", "Please enter a search query first.")
            return

        # مسح الجدول القديم
        for item in self.tree.get_children():
            self.tree.delete(item)

        q_type, ranked, pos_info = ir.search_for_gui(query, self.mode_var.get())

        if not ranked:
            self.status_var.set(f"Query Type: {q_type} | No matching documents found for '{query}'.")
            self.update_preview("No document selected.", "")
            return

        ranking_str = " > ".join([d for d, _ in ranked])
        self.status_var.set(f"Query Type: {q_type} | Matched: {len(ranked)} doc(s) | Ranking: {ranking_str}")

        for idx, (doc_id, score) in enumerate(ranked, start=1):
            self.tree.insert("", "end", values=(f"#{idx}", doc_id, f"{score:.4f}", pos_info.get(doc_id, "-")))

        # تحديد أول نتيجة تلقائياً لعرض محتواها
        first_item = self.tree.get_children()[0]
        self.tree.selection_set(first_item)
        self.on_select_doc(None)

    def on_select_doc(self, event):
        selected = self.tree.selection()
        if not selected:
            return
        values = self.tree.item(selected[0], "values")
        doc_id = values[1]
        file_path = os.path.join(self.dataset_dir, f"{doc_id}.txt")
        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            self.update_preview(f"Content of {doc_id}.txt:", content)
        else:
            self.update_preview(f"Content of {doc_id}.txt:", "[File not found in dataset folder]")

    def update_preview(self, title, content):
        self.preview_label.config(text=title)
        self.doc_text.config(state="normal")
        self.doc_text.delete("1.0", tk.END)
        self.doc_text.insert(tk.END, content)
        self.doc_text.config(state="disabled")

    def build_index(self, folder):
        # بتشغل part1 (PySpark) على الفولدر المختار وبعدها تعيد تحميل الـ index في part2
        if not os.path.exists(PART1_SCRIPT):
            messagebox.showerror("File Not Found", f"Could not find:\n{PART1_SCRIPT}\n\nPlease check the filename in gui.py.")
            return False
        self.status_var.set("Running PySpark Part 1 to build positional_index.json... Please wait.")
        self.root.update()
        try:
            subprocess.run([sys.executable, PART1_SCRIPT, folder], check=True)
            ir.load_index()
        except Exception as e:
            messagebox.showerror("PySpark Error", f"Failed to run Part 1:\n{e}")
            self.status_var.set("Error building the index.")
            return False
        self.dataset_dir = ir.dataset_folder if ir.dataset_folder else folder
        self.folder_var.set(f"Dataset: {self.dataset_dir}  ({ir.N} docs)")
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.update_preview("Document Content Preview (Click any row above to read):", "")
        self.status_var.set(f"Index built via PySpark from {self.dataset_dir} ({ir.N} documents). Ready.")
        return True

    def choose_folder(self):
        folder = filedialog.askdirectory(title="Choose the folder that contains the .txt documents", initialdir=self.dataset_dir)
        if not folder:
            return
        if self.build_index(folder):
            messagebox.showinfo("Success", f"Dataset loaded: {ir.N} documents.\npositional_index.json has been rebuilt with PySpark.")

    def rebuild_index(self):
        if self.build_index(self.dataset_dir):
            messagebox.showinfo("Success", "PySpark finished! positional_index.json has been rebuilt successfully.")

if __name__ == "__main__":
    root = tk.Tk()
    app = IRSearchApp(root)
    root.mainloop()