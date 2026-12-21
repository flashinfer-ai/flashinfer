.. _{{ objname | lower | replace('.', '-') | replace('_', '-') }}:

{{ fullname | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
   :members:
   :member-order: bysource
   :show-inheritance:
{%- if fullname == "flashinfer.moe_ep.NVLinkOneSidedAlltoAll" %}
   :exclude-members: sentinel_enabled, sentinel_max_tokens, lamport_enabled, lamport_max_tokens
{% elif fullname == "flashinfer.moe_ep.NVLinkOneSidedConfig" %}

Full constructor signature
--------------------------

The signature below includes positional arguments and deprecated options
for compatibility. Use the keyword arguments listed above for new code.

.. automethod:: NVLinkOneSidedConfig.__init__
   :no-index:
{% endif %}
{% set related = {
   "MoEEpSplitLayer": ["SplitConfig"],
   "MoEEpMegaLayer": ["MegaConfig"],
   "MoEEpAutoLayer": ["AutoConfig", "MoEEpAutoWorkspace"],
   "NVLinkOneSidedAlltoAll": ["NVLinkOneSidedConfig"],
   "NVLinkTwoSidedAlltoAll": ["NVLinkTwoSidedConfig"],
   "CakeAlltoAll": ["CakeAlltoAllConfig"],
} %}
{% if objname in related %}

{% if objname == "MoEEpAutoLayer" %}
Configuration and workspace
---------------------------
{% else %}
Configuration
-------------
{% endif %}

.. autosummary::
   :toctree: .
   :nosignatures:
   :template: autosummary/class_with_members.rst

   {{ related[objname] | join("\n   ") }}
{% endif %}
