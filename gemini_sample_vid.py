from google import genai
import base64
import time

client = genai.Client()

video_path = "/home/tzetzun/maplecg_nfs_public/tzetzun/datasets/VideoMME/data/026dzf-vc5g.mp4"
myfile = client.files.upload(file=video_path)

while not myfile.state or myfile.state.name != "ACTIVE":
    print("Processing video...")
    time.sleep(5)
    myfile = client.files.get(name=myfile.name)

interaction = client.interactions.create(
    model="gemini-3.7-flash",
    input=[
        {"type": "video", "uri": myfile.uri, "mime_type": myfile.mime_type},
        {"type": "text", "text": "Summarize this video. Then create a quiz with an answer key based on the information in this video."}
    ]
)

print(interaction.output_text)