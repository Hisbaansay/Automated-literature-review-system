import asyncio
import requests
import pdfplumber
import time
import re
from io import BytesIO
import urllib.request
import xml.etree.ElementTree as ET
from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager
from rouge import Rouge

# Disable Docker requirement
import os
from dotenv import load_dotenv

load_dotenv()
groq_api_key = os.getenv("API_Key")

os.environ["AUTOGEN_USE_DOCKER"] = "0"


# ---------- Helper Functions ----------
def search_arxiv(query, max_results=6):
    """Search arXiv API for papers"""
    base_url = "http://export.arxiv.org/api/query?"
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending"
    }
    url = base_url + urllib.parse.urlencode(params)

    try:
        response = urllib.request.urlopen(url, timeout=10)
        data = response.read().decode('utf-8')
        root = ET.fromstring(data)
        return [{
            "title": entry.find("{http://www.w3.org/2005/Atom}title").text.strip(),
            "pdf_url": next(link.attrib.get("href") for link in
                            entry.findall("{http://www.w3.org/2005/Atom}link")
                            if link.attrib.get("title") == "pdf")
        } for entry in root.findall("{http://www.w3.org/2005/Atom}entry") if
            entry.find("{http://www.w3.org/2005/Atom}title") is not None]
    except Exception as e:
        print(f"❌ Search error: {str(e)}")
        return []


def extract_text_from_pdf(pdf_url):
    """Extract text from PDF with timeout"""
    try:
        response = requests.get(pdf_url, timeout=15)
        if response.status_code == 200:
            with pdfplumber.open(BytesIO(response.content)) as pdf:
                return "\n".join(page.extract_text() for page in pdf.pages if page.extract_text())
        return "Failed to download PDF."
    except Exception as e:
        print(f"❌ PDF error: {str(e)}")
        return "Failed to download PDF."


def truncate_text(text, max_words=300):  # Reduced from 500 to 300
    """Text truncation utility"""
    return ' '.join(text.split()[:max_words])


def extract_sections(text):
    """Extract Abstract, Introduction, and Implementation sections"""
    sections = {
        'abstract': '',
        'introduction': '',
        'implementation': ''
    }

    # Define section patterns with optional numbering
    patterns = {
        'abstract': r'^\s*(?:[\d.]+\s*)?Abstract\b',
        'introduction': r'^\s*(?:[\d.]+\s*)?Introduction\b',
        'implementation': r'^\s*(?:[\d.]+\s*)?(Implementation|Methodology)\b'
    }

    current_section = None
    lines = text.split('\n')

    for line in lines:
        # Check for section headers
        for section, pattern in patterns.items():
            if re.search(pattern, line, re.IGNORECASE):
                current_section = section
                break
        else:
            # Add to current section if active
            if current_section in sections:
                sections[current_section] += line + '\n'

    # Combine and truncate relevant sections
    combined = ""
    for section in ['abstract', 'introduction', 'implementation']:
        if sections[section]:
            combined += f"{section.upper()}:\n{truncate_text(sections[section])}\n\n"

    return combined if combined else truncate_text(text)


async def process_paper(pdf_url, summarizer):
    """Paper processing pipeline with section focus"""
    text = extract_text_from_pdf(pdf_url)
    if text.startswith("Failed"):
        return None

    try:
        # Extract relevant sections
        sections_text = extract_sections(text)

        reply = await summarizer.a_generate_reply(
            messages=[{
                "role": "user",
                "content": f"FOCUS ON THESE SECTIONS:\n{sections_text}\nCreate 3-4 concise bullet points per category: "
                           "- Key contributions\n- Methodology\n- Technical details\n- Novel aspects"
            }]
        )
        time.sleep(2)
        return reply
    except Exception as e:
        print(f"❌ Processing error: {str(e)}")
        return None






# ---------- Class Definitions ----------
class CustomGroupChatManager(GroupChatManager):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.system_review = ""
        self.user_review = ""

    async def a_validate_request(self, messages, sender, config):
        """Strict command-based routing"""
        if not messages:
            return self.groupchat.agent_by_name("Human")

        last_msg = messages[-1]

        if last_msg["name"] == "Human":
            content = last_msg["content"].strip().lower()
            if content.startswith(("revise", "refine")):
                return self.groupchat.agent_by_name("Reviewer")

        return self.groupchat.agent_by_name("Human")


class EnhancedEvaluationAgent(AssistantAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rouge = Rouge()

    async def analyze_reviews(self, system_review, user_review):
        """LLM-powered comprehensive analysis"""
        try:
            # Get ROUGE scores
            scores = self.rouge.get_scores(user_review, system_review)[0]

            # Generate qualitative analysis using LLM
            analysis_prompt = f"""Compare these literature reviews:

            System Review:
            {system_review}

            User Review:
            {user_review}

            Provide detailed analysis with these sections:
            1. Key technical contributions identified
            2. Methodology comparison
            3. Implementation detail coverage
            4. Suggestions for technical depth improvement"""

            analysis = await self.a_generate_reply(
                messages=[{"role": "user", "content": analysis_prompt}]
            )

            return (
                "📊 Technical Analysis:\n"
                f"{analysis}\n\n"
                "⚙️ Quantitative Metrics:\n"
                f"- ROUGE-1 F1: {scores['rouge-1']['f'] * 100:.1f}%\n"
                f"- ROUGE-2 F1: {scores['rouge-2']['f'] * 100:.1f}%\n"
                f"- ROUGE-L F1: {scores['rouge-l']['f'] * 100:.1f}%"
            )
        except Exception as e:
            return f"❌ Analysis failed: {str(e)}"


# ---------- Main Function ----------
async def run_chat():
    """Main execution flow"""
    # User input setup
    choice = input("Choose input method (1=URLs, 2=Topic): ")

    pdf_urls = []
    papers = []

    if choice == "1":
        pdf_urls = [input(f"Paper {i + 1} URL: ") for i in range(6)]
    elif choice == "2":
        topic = input("Research topic: ")
        papers = search_arxiv(topic)
        if not papers:
            print("❌ No papers found")
            return
        print("\n🔍 Found papers:")
        for i, paper in enumerate(papers[:6]):
            print(f"{i + 1}. {paper['title']}")
        pdf_urls = [p["pdf_url"] for p in papers[:6]]
    else:
        print("❌ Invalid choice")
        return

    # Configure LLM
    llm_config = {
        "config_list": [{
            "model": "llama3-70b-8192",
            "base_url": "https://api.groq.com/openai/v1",
            "api_key": groq_api_key ,
            "temperature": 0.3,
            "max_tokens": 500,
            "price": [0.1, 0.1]
        }]
    }

    # Initialize agents
    summarizer = AssistantAgent(
        name="Summarizer",
        system_message="Analyze key sections and extract 3-4 concise bullet points per category: "
                       "1. Key contributions 2. Methodology 3. Technical details 4. Novel aspects. "
                       "Keep bullets under 15 words. Prioritize technical specificity over verbose explanations.",
        llm_config=llm_config
    )

    reviewer = AssistantAgent(
        name="Reviewer",
        system_message="Create a literature review from provided summaries of the research papers. ",
        llm_config=llm_config
    )

    evaluator = EnhancedEvaluationAgent(
        name="Evaluator",
        llm_config=llm_config
    )

    human = UserProxyAgent(
        name="Human",
        human_input_mode="ALWAYS",
        max_consecutive_auto_reply=1,
        code_execution_config={"use_docker": False}
    )

    # Configure group chat
    group_chat = GroupChat(
        agents=[human, reviewer],
        messages=[],
        max_round=2,
        send_introductions=False,
        speaker_selection_method="manual",
        allow_repeat_speaker=False
    )

    manager = CustomGroupChatManager(
        groupchat=group_chat,
        llm_config=llm_config
    )

    # Process papers and generate review
    summaries = []
    for idx, url in enumerate(pdf_urls):
        paper_title = papers[idx]['title'] if choice == "2" else f"Paper {idx + 1}"
        print(f"\n📄 Processing [{idx + 1}/{len(pdf_urls)}] {url}")

        summary = await process_paper(url, summarizer)
        if summary:
            print(f"\n📝 Technical Summary for {paper_title}:")
            print(summary)
            summaries.append(summary)
        time.sleep(3)

    # Generate initial literature review
    summary_content = "\n\n".join([f"Summary {i + 1}:\n{s}" for i, s in enumerate(summaries)])
    await human.a_send(
        message=f"TECHNICAL SUMMARIES:\n{summary_content}",
        recipient=manager,
        request_reply=True
    )

    # Store system review
    manager.system_review = next((msg["content"] for msg in group_chat.messages
                                  if msg["name"] == "Reviewer"), "")

    # Main interaction loop
    while True:
        try:
            user_input = input("\n💬 Enter command (evaluate/revise/exit): ").strip()

            if not user_input:
                continue

            command = user_input.split()[0].lower()
            content = " ".join(user_input.split()[1:])

            if command == "exit":
                break

            if command == "evaluate":
                print("📝 Paste your technical review (type 'END' on new line):")
                user_review_lines = []
                while True:
                    line = input()
                    if line.strip().upper() == "END":
                        break
                    user_review_lines.append(line)
                content = "\n".join(user_review_lines)

                if not content:
                    print("❌ Empty review provided")
                    continue

                analysis = await evaluator.analyze_reviews(
                    manager.system_review,
                    content
                )
                print(f"\n{analysis}")

            elif command in ["revise", "refine"]:
                await human.a_send(
                    message=user_input,
                    recipient=manager,
                    request_reply=True
                )
                manager.system_review = next((msg["content"] for msg in group_chat.messages
                                              if msg["name"] == "Reviewer"), "")

            else:
                print("❌ Invalid command. Use 'evaluate', 'revise', or 'exit'")

        except KeyboardInterrupt:
            print("\n⚠️  Session interrupted")
            break

    print("✅ Session ended")


if __name__ == "__main__":
    asyncio.run(run_chat())