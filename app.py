from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, HTMLResponse
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import asyncio
import os
import pathlib

BASE_DIR = pathlib.Path(__file__).parent

# Load environment variables from .env file
# Asegúrate de tener GOOGLE_API_KEY en tu archivo .env
load_dotenv()

app = FastAPI(title="Log Analyzer Agent")

# Log analysis prompt template
log_analysis_prompt_text = """
You are a senior site reliability engineer.

Analyze the following application logs.

1. Identify the main errors or failures.
2. Explain the likely root cause in simple terms.
3. Suggest practical next steps to fix or investigate.
4. Mention any suspicious patterns or repeated issues.

Logs:
{log_data}

Respond in clear paragraphs. Avoid jargon where possible.
"""

# 1. Uso de PromptTemplate nativo
prompt = PromptTemplate.from_template(log_analysis_prompt_text)

# 2. Inicializar Gemini
# Nota: Utilizamos "gemini-1.5-flash" como estándar actual.
# Si el endpoint de la versión 2.5 ya está disponible en tu proyecto,
# simplemente cambia este string a "gemini-2.5-flash".
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.1
)

# 3. Implementación de LCEL (LangChain Expression Language)
chain = prompt | llm


def split_logs(log_text: str):
    """
    Split log text into manageable chunks.
    Optimizado para la gran ventana de contexto de Gemini.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=100000,  # Aumentado drásticamente (Gemini soporta millones de tokens)
        chunk_overlap=5000  # Solapamiento proporcional para no perder contexto entre cortes
    )
    return splitter.split_text(log_text)


def analyze_logs(log_text: str):
    """Analyze logs by splitting and processing each chunk"""
    chunks = split_logs(log_text)
    combined_analysis = []

    for chunk in chunks:
        # Invocar la cadena LCEL pasándole el diccionario con la variable
        result = chain.invoke({"log_data": chunk})
        combined_analysis.append(result.content)

    # Separador visual más claro entre análisis de diferentes fragmentos
    return "\n\n---\n\n".join(combined_analysis)


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main HTML page"""
    try:
        with open(BASE_DIR / "index.html", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return HTMLResponse(content="<h1>index.html not found</h1>", status_code=404)


@app.post("/analyze")
async def analyze_log_file(file: UploadFile = File(...)):
    """Analyze uploaded log file"""
    if not file.filename or not file.filename.endswith(".txt"):
        return JSONResponse(
            status_code=400,
            content={"error": "Only .txt log files are supported"}
        )

    try:
        content = await file.read()
        log_text = content.decode("utf-8", errors="ignore")

        if not log_text.strip():
            return JSONResponse(
                status_code=400,
                content={"error": "Log file is empty"}
            )

        insights = await asyncio.to_thread(analyze_logs, log_text)

        return {"analysis": insights}

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"Error analyzing logs: {str(e)}"}
        )


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    # 4. Actualizado para verificar la key de Google
    api_key_set = bool(os.getenv("GOOGLE_API_KEY"))
    return {
        "status": "healthy",
        "google_api_key_configured": api_key_set
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)