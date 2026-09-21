// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

contract VoiceAnchor {
    mapping(bytes16 => bytes32) public anchors;

    event Anchored(bytes16 indexed id, bytes32 hash, uint256 timestamp);

    function anchor(bytes16 id, bytes32 h) external {
        anchors[id] = h;
        emit Anchored(id, h, block.timestamp);
    }
}
