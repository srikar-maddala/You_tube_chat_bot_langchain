from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter

video_id = "aircAruvnKk"

try:
    transcript_list = YouTubeTranscriptApi().fetch(
        video_id,
        languages=["en"]
    )

    transcript = " ".join(chunk.text for chunk in transcript_list)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([transcript])
    print("Number of chunks:", len(chunks))
    print("\nFirst chunk:")
    print(chunks[0].page_content)

   

except TranscriptsDisabled:
    print("No captions available for this video.")