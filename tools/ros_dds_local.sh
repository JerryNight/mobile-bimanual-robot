#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# WSL2 + 多网卡/VPN 环境下 FastDDS 组播发现可能失效（ros2 node list 看不到节点、
# talker/listener 互相收不到）。本脚本生成一个只白名单 eth0(第一个 IP) 的
# FastDDS XML profile，用该 IP 作为 unicast initial peer，绕过组播。
#
# 用法（在启动任何 ros2 命令的终端里先 source 一次）：
#     source tools/ros_dds_local.sh
# WSL 每次重启 IP 会变，所以 XML 在运行时生成到 /tmp/fastdds_local.xml。
# ---------------------------------------------------------------------------
_ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
if [ -z "$_ip" ]; then
  echo "ros_dds_local: 找不到本机 IP（hostname -I 为空）" >&2
  return 1 2>/dev/null || exit 1
fi
cat > /tmp/fastdds_local.xml <<EOF
<?xml version="1.0" encoding="UTF-8" ?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors>
    <transport_descriptor>
      <transport_id>udp_local</transport_id>
      <type>UDPv4</type>
      <interfaceWhiteList>
        <address>${_ip}</address>
      </interfaceWhiteList>
    </transport_descriptor>
  </transport_descriptors>
  <participant profile_name="local_participant" is_default_profile="true">
    <rtps>
      <userTransports>
        <transport_id>udp_local</transport_id>
      </userTransports>
      <useBuiltinTransports>false</useBuiltinTransports>
      <builtin>
        <initialPeersList>
          <locator><udpv4><address>${_ip}</address></udpv4></locator>
        </initialPeersList>
      </builtin>
    </rtps>
  </participant>
</profiles>
EOF
export FASTRTPS_DEFAULT_PROFILES_FILE=/tmp/fastdds_local.xml
echo "ros_dds_local: FastDDS 使用 ${_ip} (unicast initial peer) -> $FASTRTPS_DEFAULT_PROFILES_FILE"