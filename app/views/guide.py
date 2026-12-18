"""
How it works: what an ID means, what to try, and how to read the colours.
"""

# Import libraries for the interface
import streamlit as st

# Import custom assetiq modules and the shared page helpers
import ui
from assetiq.dashboard_data import METHOD_LABELS
from assetiq.dashboard_theme import BETTER, LEVEL, NO_BENCHMARK, WORSE, badge_html


def main() -> None:
    ui.page_header('How it works', 'What the tracker does, what to try, and how to read the dashboard.')

    left, right = st.columns([3, 2], gap = 'medium')
    with left:
        with ui.card('ids', 'What does an ID mean?', 'The idea behind every number in this dashboard.'):
            st.markdown(
                "The tracker gives every distinct person it sees a number and tries to keep that number on the same person "
                "for as long as they stay in view.\n\n"
                "- Step in front of the camera and you get **ID 1**. Someone else steps in and gets **ID 2**.\n"
                "- You both keep your numbers while you move, cross paths or are briefly blocked. Keeping them is what "
                "**IDF1** measures.\n"
                "- Leave the frame for longer than the lost-track memory (1 s by default) and you come back with a "
                "**new ID**. This is short-term tracking, not face or person recognition.\n\n"
                "For AssetIQ the person becomes a scratch: one scratch keeps one ID across every frame it appears in, so "
                "the inspection report lists it once."
            )
        with ui.card('try', 'What should I try?', 'Five quick experiments, each showing one strength or weakness.'):
            st.markdown(
                "1. **Webcam, DeepSORT.** Walk around: your ID should hold. Cover the lens for a moment: it should come back.\n"
                "2. **Two people cross.** Compare SORT with DeepSORT. SORT only knows positions, so it can swap you.\n"
                "3. **Leave for five seconds.** You return as a new ID with every tracker. Raise the lost-track memory "
                "and try again.\n"
                "4. **MOT17-09, frozen setting.** Run SORT to the end: the dashboard checks the score against the stored "
                "benchmark.\n"
                "5. **A moving-camera clip in Compare.** Watch the IoU matcher hand out far more IDs than there are people."
            )
    with right:
        with ui.card('colours', 'How do I read the colours?',
                     'Colour never works alone: every judgement also has an arrow or a symbol and a word.'):
            st.html(
                '<div style="display:flex;flex-direction:column;gap:0.5rem">'
                f'<div>{badge_html(BETTER, "better")} than the benchmark</div>'
                f'<div>{badge_html(WORSE, "worse")} than the benchmark</div>'
                f'<div>{badge_html(LEVEL, "level")} within tolerance</div>'
                f'<div>{badge_html(NO_BENCHMARK, "no benchmark")} nothing to compare with</div>'
                '</div>'
            )
            st.caption('The arrow shows which way the number moved; the word says whether that is good. Fewer ID '
                       'switches is a down arrow that still reads better.')
            st.html(ui.legend_html())
            st.caption('Tracker colours: the grey IoU matcher is the baseline, teal DeepSORT the recommended tracker '
                       '(D013), amber ByteTrack the fallback. Red and green are kept for worse and better.')
        with ui.card('trackers', 'What are the four trackers?', 'From the naive baseline to appearance matching.'):
            for method in ui.METHODS:
                st.markdown(f'**{METHOD_LABELS[method]}.** {ui.METHOD_HELP[method]}')
        with ui.card('limits', 'What are the limits?', 'Read every number with these in mind.'):
            st.markdown(
                "- The detector is COCO-pretrained YOLO11n and only finds **people**; damage detection comes later.\n"
                "- DeepSORT's appearance model is an ImageNet ResNet-18, never trained to tell people apart, so treat it as a lower bound.\n"
                "- Speeds are for this computer. The MOT17 frames stay local under their non-commercial licence."
            )


main()
