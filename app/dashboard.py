"""
AssetIQ tracking dashboard.

Run the four trackers from the MOT17 benchmark on a webcam, a video file or a
MOT17 sequence, compare them on the same clip, and browse the stored experiment
results. Start it from the repository root, where .streamlit/config.toml lives:

    streamlit run app/dashboard.py
"""

# Import libraries for the interface
import streamlit as st

# Import the shared page helpers next to this file
import ui

st.set_page_config(
    page_title = 'AssetIQ tracking dashboard',
    page_icon = str(ui.ASSETS / 'favicon.svg'),
    layout = 'wide',
    initial_sidebar_state = 'expanded',
)
ui.init_state()
ui.inject_css()
st.logo(str(ui.ASSETS / 'logo.svg'), icon_image = str(ui.ASSETS / 'mark.svg'), size = 'large')

# Pages grouped by purpose: run trackers, study the evidence, learn the ideas
pages = {
    'Track': [
        st.Page('views/live.py', title = 'Live run', icon = ':material/videocam:', default = True),
        st.Page('views/compare.py', title = 'Compare trackers', icon = ':material/compare_arrows:'),
    ],
    'Research': [
        st.Page('views/experiments.py', title = 'Experiment results', icon = ':material/science:'),
    ],
    'Learn': [
        st.Page('views/guide.py', title = 'How it works', icon = ':material/menu_book:'),
    ],
}
page = st.navigation(pages, position = 'sidebar')

# Page controls go between the navigation and the status block, which stays at the bottom
st.session_state['_controls_slot'] = st.sidebar.container()
with st.sidebar:
    st.html(ui.status_block())

page.run()
