from __future__ import annotations

from src.api.routes import list_landmarks, optimize_from_precomputed, straight_line_demo_instance
from src.api.schemas import OptimizeRouteRequest
from src.ui.components import format_distance


def main() -> None:
    try:
        import streamlit as st
        from streamlit_folium import st_folium
    except ImportError as exc:
        raise RuntimeError("Streamlit UI requires `streamlit` and `streamlit-folium`. Install with `pip install -e .[ui]`.") from exc

    from src.geo.rendering import render_route_map

    st.set_page_config(page_title="Walking Tour RL", layout="wide")
    city = st.sidebar.selectbox("City", ["manhattan", "london", "beijing", "paris"])
    encoder = st.sidebar.selectbox("Encoder", ["transformer", "gru"])
    decode_mode = st.sidebar.selectbox("Decode", ["greedy", "sample"])
    landmarks = list_landmarks(city)
    by_name = {lm.name: lm for lm in landmarks}
    selected_names = st.multiselect("Landmarks", list(by_name), default=list(by_name)[:5])
    start_name = st.selectbox("Start", selected_names or list(by_name))
    if st.button("Optimize") and selected_names:
        ids = [by_name[name].landmark_id for name in selected_names]
        request = OptimizeRouteRequest(
            city=city,
            landmark_ids=ids,
            start_landmark_id=by_name[start_name].landmark_id,
            encoder_type=encoder,
            decode_mode=decode_mode,
        )
        instance = straight_line_demo_instance(request)
        route = None
        response = optimize_from_precomputed(request, instance, route=route)
        st.metric("Distance", format_distance(response.metrics.total_distance_m))
        st.metric("Walking time", f"{response.metrics.estimated_walking_time_min:.0f} min")
        rendered_route = [instance.landmarks.index(next(lm for lm in instance.landmarks if lm.landmark_id == stop.landmark.landmark_id)) for stop in response.route]
        fmap = render_route_map(instance.landmarks, rendered_route, instance.path_cache)
        st_folium(fmap, use_container_width=True, height=600)
        st.table([{"Order": stop.order, "Stop": stop.landmark.name} for stop in response.route])


if __name__ == "__main__":
    main()

