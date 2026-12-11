# Udyami Yojna – AI-Powered Government Scheme Assistant

An intelligent chatbot designed to make information about Bihar's Udyami Yojna schemes easier to understand and access. It helps users navigate scheme details, eligibility criteria, application procedures, financial assistance, project lists, and other important information through a simple conversational interface.

The goal of this project is simple: **make government scheme information more accessible, understandable, and easier to navigate, especially for people who may struggle to find the right information across lengthy official documents.**

## What does it do?

The chatbot supports two major government schemes:

- **Mukhyamantri Udyami Yojna (MMUY):** Provides information about eligibility, application procedures, required documents, financial assistance, project details, and other scheme-related guidelines.
- **Bihar Laghu Udyami Yojna (BLUY):** Helps users understand the scheme, its eligible activities, and relevant guidelines.

Instead of searching through multiple documents, users can simply ask questions in a conversational manner.

### Key Features

- **AI-powered question answering:** Retrieves relevant information from a curated knowledge base instead of relying entirely on the language model's general knowledge.
- **Bilingual communication:** Supports English, Hindi, and Hinglish conversations with automatic language detection.
- **Scheme identification:** Recognizes whether a user is asking about MMUY or BLUY and maintains the selected scheme throughout the conversation.
- **Context-aware conversations:** Remembers recent interactions, allowing users to ask follow-up questions without repeating the entire context.
- **Detailed project information:** Retrieves information about eligible projects, machinery specifications, production capacity, electricity requirements, estimated costs, and working capital.
- **Issue reporting system:** Allows users to report unresolved queries or problems through the chatbot.
- **Structured issue logging:** Extracts user details such as name, application ID or mobile number, district, and issue using an LLM-powered structured output parser.
- **Session management:** Generates unique user IDs and automatically removes inactive sessions after a predefined timeout.

## How It Works

The application combines a retrieval-based question-answering system with an LLM-powered agent.

1. **User Input:** The user sends a question through the chat interface.
2. **Language Detection:** A trained Hinglish classifier identifies Hindi-English mixed conversations. If the confidence is low or the input is not Hinglish, Lingua is used as a fallback for language detection.
3. **Scheme Identification:** The system identifies whether the question relates to MMUY or BLUY. If the scheme is unclear, it asks the user for clarification.
4. **Agent-Based Routing:** A LangChain tool-calling agent determines which knowledge base or functionality should handle the request.
5. **Information Retrieval:** Relevant documents are retrieved from FAISS vector stores using semantic similarity or Maximal Marginal Relevance (MMR).
6. **Response Generation:** The retrieved information is passed to the language model to generate a conversational response in the user's preferred language.
7. **Issue Reporting:** If the user needs additional assistance, the chatbot collects the required details and logs the issue in an Excel file.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| FastAPI | Backend and API endpoints |
| LangChain | Agent orchestration and retrieval tools |
| FAISS | Vector storage and semantic search |
| Jina Embeddings | Text embedding generation |
| Ollama | Local LLM execution |
| Qwen 2.5 (3B) | Language understanding and response generation |
| Lingua | Language detection fallback |
| Scikit-learn | Hinglish classification pipeline |
| Pandas | Structured issue logging |
| Pydantic | Data validation and structured output extraction |
| UUID | Unique user session identification |

## Architecture

The application follows a modular retrieval and agent-based architecture.

**Knowledge Retrieval**
- Separate FAISS indexes are maintained for different sections of the schemes.
- MMUY and BLUY have dedicated retrieval tools.
- A separate retrieval tool handles detailed project and machinery information.
- A dedicated tool handles general scheme-related questions.

**LLM and Agent Layer**
- Qwen 2.5 (3B) runs locally through Ollama.
- LangChain's tool-calling agent selects the appropriate tool based on the user's query.
- Conversation memory maintains recent interactions.

**Issue Management**
- The chatbot extracts information from natural-language messages.
- Missing information is collected through follow-up questions.
- Once all required details are available and the issue is validated, the record is stored in an Excel file.

## Project Structure

A simplified representation of the project structure:

```text
Udyami-Yojna/
│
├── Embeddings/
│   ├── tool001/
│   ├── tool10/
│   ├── tool11/
│   ├── tool13/
│   └── en_hinglish_classifier.pkl
│
├── server_helpdesk.py
├── helpline_log.xlsx
└── README.md
```

*Note: The structure above represents the components referenced in the backend code. Additional frontend and configuration files may exist in the complete project.*

## Running the Project

### Prerequisites

- Python 3.10+
- Ollama
- Qwen 2.5 (3B)
- Jina AI API key

### 1. Clone the Repository

```bash
git clone <repository-url>
cd Udyami-Yojna
```

### 2. Install Dependencies

```bash
pip install fastapi uvicorn langchain langchain-community langchain-ollama faiss-cpu pandas lingua-language-detector scikit-learn openpyxl pydantic
```

### 3. Configure Ollama

Install Ollama and pull the required model:

```bash
ollama pull qwen2.5:3b
```

Make sure Ollama is running locally.

### 4. Configure API Credentials

Add your Jina API key to the embedding configuration.

```python
shared_embeddings = JinaEmbeddings(
    model_name="jina-embeddings-v2-base-de",
    jina_api_key="YOUR_JINA_API_KEY"
)
```

### 5. Start the Backend

```bash
uvicorn server_helpdesk:app --reload
```

The backend will be available at:

```text
http://127.0.0.1:8000
```

### 6. Check Server Status

Visit:

```text
http://127.0.0.1:8000/ping
```

A successful response should return the server status and current timestamp.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/chat` | Processes user messages and returns chatbot responses. |
| GET | `/ping` | Checks whether the backend is running. |

### Chat Request Example

```json
{
    "text": "What is Mukhyamantri Udyami Yojna?",
    "user_id": "unique-user-id"
}
```

The response includes:
- Generated chatbot response.
- User session ID.
- Intermediate agent execution steps.
- Issue logging information, if applicable.

## Future Improvements

There are several areas where the project can be extended:

- Integrating additional Bihar government schemes into the same architecture.
- Improving retrieval accuracy through better document chunking and reranking.
- Adding multilingual support beyond Hindi and English.
- Introducing an administrative dashboard to monitor and manage reported issues.
- Migrating issue records from Excel to a dedicated database.
- Improving session persistence so conversations can be recovered across server restarts.
- Adding automated evaluation to measure answer accuracy and retrieval performance.

## A Note on the Project

This project was built around a practical problem: government scheme information is often spread across lengthy documents, making it difficult for applicants to locate specific answers.

By combining semantic search, language detection, conversational memory, and tool-based AI agents, the chatbot aims to bridge that gap and provide a more accessible way for people to understand the schemes.

**Built with Python, LangChain, FAISS, FastAPI, and Ollama.**
