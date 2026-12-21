.. _{{ fullname | lower | replace('.', '-') | replace('_', '-') }}:

{{ objname | escape | underline }}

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
{% elif fullname == "flashinfer.moe_ep.MoEEpCommunication" %}

Dispatch result
---------------

.. autoclass:: MoEEpDispatchResult
{% endif %}
