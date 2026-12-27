import streamlit as st
from supabase import create_client


# Database connection (Service Role)
@st.cache_resource
def get_supabase_client():

    supabase_url = st.secrets["SUPABASE_URL"]
    supabase_key = st.secrets["SUPABASE_SERVICE_KEY"]

    return create_client(
        supabase_url,
        supabase_key
    )


# Authentication connection (Anon Key)
def get_auth_client():

    supabase_url = st.secrets["SUPABASE_URL"]
    supabase_key = st.secrets["SUPABASE_ANON_KEY"]

    return create_client(
        supabase_url,
        supabase_key
    )