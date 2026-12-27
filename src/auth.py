import streamlit as st

from src.supabase_client import (
    get_supabase_client,
    get_auth_client
)


# ==========================================
# 1. SUPER ADMIN AUTHORIZATION
# ==========================================

def require_super_admin():

    user_id = st.session_state.get("user_id")

    if not user_id:
        raise PermissionError(
            "Please login first."
        )

    supabase = get_supabase_client()

    response = (
        supabase.table("super_admins")
        .select("id")
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )

    if not response.data:
        raise PermissionError(
            "Only Super Admin can perform this operation."
        )


# ==========================================
# 2. USER AUTHENTICATION
# ==========================================

def authenticate_user(email, password):

    auth_client = get_auth_client()

    response = auth_client.auth.sign_in_with_password({
        "email": email,
        "password": password
    })

    if not response.user:
        raise ValueError("Login failed.")

    user_id = str(response.user.id)

    supabase = get_supabase_client()

    # Check Super Admin
    admin_response = (
        supabase.table("super_admins")
        .select("id")
        .eq("user_id", user_id)
        .execute()
    )

    if admin_response.data:

        return {
            "user_id": user_id,
            "email": email,
            "role": "super_admin",
            "organization_id": None
        }

    # Check Organization Admin
    user_response = (
        supabase.table("organization_users")
        .select("organization_id, role")
        .eq("user_id", user_id)
        .execute()
    )

    if not user_response.data:
        raise ValueError(
            "No organization assigned to this account."
        )

    organization = user_response.data[0]

    org_response = (
        supabase.table("organizations")
        .select("organization_name, status")
        .eq("id", organization["organization_id"])
        .single()
        .execute()
    )

    if org_response.data["status"] != "active":
        raise ValueError(
            "Your organization account is inactive."
        )

    return {
        "user_id": user_id,
        "email": email,
        "role": organization["role"],
        "organization_id": organization["organization_id"],
        "organization_name": org_response.data["organization_name"]
    }


# ==========================================
# 3. CREATE ORGANIZATION
# ==========================================

def create_organization(
    organization_name,
    organization_type
):

    require_super_admin()

    organization_name = organization_name.strip()

    if not organization_name:
        raise ValueError(
            "Organization name cannot be empty."
        )

    allowed_types = [
        "college",
        "school",
        "office",
        "coaching"
    ]

    organization_type = organization_type.strip().lower()

    if organization_type not in allowed_types:
        raise ValueError(
            "Invalid organization type."
        )

    supabase = get_supabase_client()

    existing = (
        supabase.table("organizations")
        .select("id")
        .eq("organization_name", organization_name)
        .execute()
    )

    if existing.data:
        raise ValueError(
            "Organization already exists."
        )

    response = (
        supabase.table("organizations")
        .insert({
            "organization_name": organization_name,
            "organization_type": organization_type,
            "status": "active"
        })
        .execute()
    )

    if not response.data:
        raise RuntimeError(
            "Organization creation failed."
        )

    return response.data[0]


# ==========================================
# 4. GET ORGANIZATIONS
# ==========================================

def get_organizations():

    require_super_admin()

    supabase = get_supabase_client()

    response = (
        supabase.table("organizations")
        .select("*")
        .order("organization_name")
        .execute()
    )

    return response.data or []


# ==========================================
# 5. UPDATE ORGANIZATION STATUS
# ==========================================

def update_organization_status(
    organization_id,
    status
):

    require_super_admin()

    if status not in ("active", "inactive"):
        raise ValueError(
            "Status must be active or inactive."
        )

    supabase = get_supabase_client()

    response = (
        supabase.table("organizations")
        .update({
            "status": status
        })
        .eq("id", organization_id)
        .execute()
    )

    if not response.data:
        raise RuntimeError(
            "Organization status could not be updated."
        )

    return True


# ==========================================
# 6. CREATE ORGANIZATION ADMIN
# ==========================================

def create_organization_admin(
    organization_id,
    email,
    password
):

    require_super_admin()

    email = email.strip().lower()

    if not email or "@" not in email:
        raise ValueError(
            "Enter a valid email address."
        )

    if len(password) < 8:
        raise ValueError(
            "Password must contain at least 8 characters."
        )

    supabase = get_supabase_client()

    # Verify organization exists and is active.
    organization_response = (
        supabase.table("organizations")
        .select("id, status")
        .eq("id", organization_id)
        .limit(1)
        .execute()
    )

    if not organization_response.data:
        raise ValueError(
            "Organization not found."
        )

    organization = organization_response.data[0]

    if organization["status"] != "active":
        raise ValueError(
            "Cannot create admin for an inactive organization."
        )

    # Create Auth user using server-side Admin API.
    user_response = supabase.auth.admin.create_user({
        "email": email,
        "password": password,
        "email_confirm": True
    })

    if not user_response.user:
        raise RuntimeError(
            "Admin account could not be created."
        )

    user_id = str(user_response.user.id)

    try:

        # Assign the user to the selected organization.
        supabase.table("organization_users").insert({
            "organization_id": organization_id,
            "user_id": user_id,
            "role": "organization_admin"
        }).execute()

    except Exception:

        # Avoid leaving an unassigned Auth account.
        supabase.auth.admin.delete_user(user_id)

        raise

    return {
        "user_id": user_id,
        "email": email,
        "organization_id": organization_id,
        "role": "organization_admin"
    }


# ==========================================
# 7. LOGOUT
# ==========================================

def logout_user():

    st.session_state.clear()
    st.rerun()