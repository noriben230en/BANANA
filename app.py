import streamlit as st
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image

CLASSES = ["overripe", "ripe", "rotten", "unripe"]

# 英語のクラス名を日本語表示に変換する
LABELS = {
    "unripe": {
        "name": "🟢 未熟（青い）",
        "desc": "まだ固くて甘さは控えめ。常温で追熟させましょう。",
    },
    "ripe": {
        "name": "🟡 食べごろ",
        "desc": "甘さと食感のバランスがいい時期。そのまま食べるのがおすすめです。",
    },
    "overripe": {
        "name": "🟠 完熟",
        "desc": "甘さと香りがピーク。バナナケーキやスムージーにもぴったりです。",
    },
    "rotten": {
        "name": "🟤 傷んでいる可能性",
        "desc": "発酵したような匂いがしたら、食べるのを避けてください。",
    },
}

# たたき台（index.html）ベースの完熟度チェッカー用データ
STAGES = [
    {"color": "#5f9e3a", "name": "ステージ1：真っ青", "label": "まだ固くて渋い。もう少し待とう",
     "sweetness": 1, "sweetness_text": "かなり控えめ", "texture": "固くて粉っぽい",
     "best_for": "常温で追熟させる", "wait": "食べごろまで3〜5日ほど"},
    {"color": "#9dbb3f", "name": "ステージ2：青みが残る黄緑", "label": "少しずつ黄色くなってきた",
     "sweetness": 2, "sweetness_text": "控えめ", "texture": "しっかり固め",
     "best_for": "常温で追熟させる", "wait": "食べごろまで2〜3日ほど"},
    {"color": "#d8c93a", "name": "ステージ3：黄色に青み少し", "label": "あと一歩で食べごろ",
     "sweetness": 3, "sweetness_text": "ほんのり甘い", "texture": "固めでさっぱり",
     "best_for": "甘さ控えめが好きな人に", "wait": "食べごろまで1〜2日ほど"},
    {"color": "#f2d13d", "name": "ステージ4：きれいな黄色", "label": "バランスのいい食べごろ",
     "sweetness": 4, "sweetness_text": "しっかり甘い", "texture": "なめらかで程よい固さ",
     "best_for": "そのまま食べるのに最適", "wait": "今が食べごろ"},
    {"color": "#eebd2e", "name": "ステージ5：黄色＋斑点少し", "label": "甘さが増してきた完熟のはじめ",
     "sweetness": 5, "sweetness_text": "とても甘い", "texture": "やわらかくなめらか",
     "best_for": "そのまま／ヨーグルトに", "wait": "今が食べごろ（1〜2日以内）"},
    {"color": "#d99a2b", "name": "ステージ6：シュガースポット多め", "label": "甘さと香りがピーク",
     "sweetness": 5, "sweetness_text": "濃厚な甘さ", "texture": "かなりやわらかい",
     "best_for": "バナナケーキ／スムージー", "wait": "今日中がおすすめ"},
    {"color": "#a86f2c", "name": "ステージ7：茶色が広がった完熟", "label": "加工用にぴったり。傷みとの見分けは香りで",
     "sweetness": 5, "sweetness_text": "濃厚（発酵臭がしたら避けて）", "texture": "とろとろ",
     "best_for": "冷凍してスムージー／焼き菓子", "wait": "すぐに加工か冷凍を"},
]


@st.cache_resource
def load_model():
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, 4)
    model.load_state_dict(torch.load("banana_model.pth", map_location="cpu"))
    model.eval()
    return model


tf = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

st.title("🍌 バナナ成熟度判定")
st.caption("バナナの写真から成熟度を判定したり、皮の色から食べごろをチェックしたりできます。")

tab_photo, tab_color = st.tabs(["📷 写真で判定", "🎨 色でチェック"])

with tab_photo:
    file = st.file_uploader("バナナの写真を選んでください", type=["jpg", "jpeg", "png"])

    if file:
        img = Image.open(file).convert("RGB")
        st.image(img, width=300)
        with torch.no_grad():
            probs = torch.softmax(load_model()(tf(img).unsqueeze(0)), dim=1)[0]
        results = sorted(zip(CLASSES, probs.tolist()), key=lambda t: -t[1])

        best_class, best_prob = results[0]
        st.subheader(f"判定結果：{LABELS[best_class]['name']}（{best_prob:.1%}）")
        st.write(LABELS[best_class]["desc"])

        st.write("**くわしい内訳**")
        for c, p in results:
            st.write(f"{LABELS[c]['name']}：{p:.1%}")
            st.progress(p)

with tab_color:
    st.write("手元のバナナの皮の色に一番近いステージを選んでください。")

    swatches = "".join(
        f'<span style="display:inline-block;width:1.6rem;height:1.6rem;border-radius:50%;'
        f'background:{s["color"]};margin-right:.35rem;border:1px solid #ccc"></span>'
        for s in STAGES
    )
    st.markdown(swatches, unsafe_allow_html=True)

    stage_no = st.slider("完熟度（1：青い 〜 7：完熟）", min_value=1, max_value=7, value=4)
    stage = STAGES[stage_no - 1]

    st.markdown(
        f'<div style="border-left:8px solid {stage["color"]};padding:.25rem 0 .25rem 1rem">'
        f'<h3 style="margin:0">{stage["name"]}</h3><p style="margin:.25rem 0">{stage["label"]}</p></div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.metric("甘さ", stage["sweetness_text"])
        st.progress(stage["sweetness"] / 5)
        st.write(f"**食感：** {stage['texture']}")
    with col2:
        st.write(f"**おすすめの食べ方：** {stage['best_for']}")
        st.write(f"**あとどれくらい？** {stage['wait']}")

    st.divider()
    st.subheader("おいしく保存するコツ")
    st.markdown(
        "- **青いうちは常温で。** 冷蔵庫に入れると追熟が止まってしまいます。\n"
        "- **黄色くなったら冷蔵OK。** 皮は黒くなりますが、中身はおいしさを保てます。\n"
        "- **早く熟させたいとき**は、りんごと一緒に袋に入れるとエチレンガスで追熟が進みます。\n"
        "- **食べきれない完熟バナナ**は皮をむいて冷凍。スムージーやアイスにぴったりです。"
    )
    st.subheader("シュガースポットって何？")
    st.write(
        "皮に出る茶色い斑点は「シュガースポット」。"
        "でんぷんが糖に変わって甘くなったサインで、傷んでいるわけではありません。"
        "斑点が増えるほど甘く、香りも強くなります。"
    )
