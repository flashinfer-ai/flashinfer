.. _{{ objname | lower | replace('.', '-') | replace('_', '-') }}:

{{ fullname | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
   :members:
   :member-order: bysource
   :show-inheritance:
{%- if fullname == "flashinfer.moe_ep.NVLinkOneSidedAlltoAll" %}
   :exclude-members: sentinel_enabled, sentinel_max_tokens, lamport_enabled, lamport_max_tokens

.. _moe-ep-sentinel-bit-patterns:

Sentinel bit patterns
---------------------

Sentinel uses reserved bit patterns to mark data that has yet to arrive.
It rewrites inputs that match these patterns.

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Data
     - Input
     - Rewritten value
   * - NVFP4 activation
     - ``-0``
     - ``+0``
   * - BF16 activation pair
     - ``0xFFFFFFFF``
     - ``0x7FFF7FFF``
   * - FP8 activations, FP32 or E4M3 scales, FP32 routing weights
     - ``0xFFFFFFFF``
     - ``0x7FFFFFFF``
   * - Expert ID
     - ``0x88888888``
     - ``invalid_expert_id``
   * - BF16 expert output during combine
     - ``0xFFFF``
     - ``0x7FFF``

Dispatch checks each NVFP4 element and each complete 32-bit word for
the other formats. MXFP8 scale bytes are preserved. Combine checks
each BF16 element. Use fence when packed inputs must arrive byte for byte.

For the same routing and finite BF16 expert outputs, sentinel and fence
sum contributions in the same order when low-precision combine is disabled.
The protocols can place tokens in different slots, so compare results
in the original token order after combine.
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
   :template: autosummary/moe_ep_class.rst

   {{ related[objname] | join("\n   ") }}
{% endif %}
